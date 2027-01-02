#include "stratum/rhi/shader_cross.hpp"
#include "stratum/rhi/shader_cache.hpp"
#include "stratum/core/log.hpp"

#include <algorithm>
#include <bit>
#include <cctype>
#include <cmath>
#include <cstring>
#include <format>
#include <fstream>
#include <sstream>
#include <unordered_map>
#include <unordered_set>

namespace stratum::rhi {

namespace {

// ============================================================================
// SPIR-V Core Opcodes, Decorations, Storage Classes, BuiltIns & GLSL.std.450
// ============================================================================
constexpr uint16_t kSpvOpUndef = 1u;
constexpr uint16_t kSpvOpName = 5u;
constexpr uint16_t kSpvOpMemberName = 6u;
constexpr uint16_t kSpvOpExtInstImport = 11u;
constexpr uint16_t kSpvOpExtInst = 12u;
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
constexpr uint16_t kSpvOpTypeFunction = 33u;
constexpr uint16_t kSpvOpConstantTrue = 41u;
constexpr uint16_t kSpvOpConstantFalse = 42u;
constexpr uint16_t kSpvOpConstant = 43u;
constexpr uint16_t kSpvOpConstantComposite = 44u;
constexpr uint16_t kSpvOpConstantNull = 46u;
constexpr uint16_t kSpvOpFunction = 54u;
constexpr uint16_t kSpvOpFunctionParameter = 55u;
constexpr uint16_t kSpvOpFunctionEnd = 56u;
constexpr uint16_t kSpvOpVariable = 59u;
constexpr uint16_t kSpvOpImageTexelPointer = 60u;
constexpr uint16_t kSpvOpLoad = 61u;
constexpr uint16_t kSpvOpStore = 62u;
constexpr uint16_t kSpvOpAccessChain = 65u;
constexpr uint16_t kSpvOpInBoundsAccessChain = 66u;
constexpr uint16_t kSpvOpDecorate = 71u;
constexpr uint16_t kSpvOpMemberDecorate = 72u;
constexpr uint16_t kSpvOpVectorExtractDynamic = 77u;
constexpr uint16_t kSpvOpVectorShuffle = 79u;
constexpr uint16_t kSpvOpCompositeConstruct = 80u;
constexpr uint16_t kSpvOpCompositeExtract = 81u;
constexpr uint16_t kSpvOpCompositeInsert = 82u;
constexpr uint16_t kSpvOpCopyObject = 83u;
constexpr uint16_t kSpvOpTranspose = 84u;
constexpr uint16_t kSpvOpSampledImage = 86u;
constexpr uint16_t kSpvOpImageSampleImplicitLod = 87u;
constexpr uint16_t kSpvOpImageSampleExplicitLod = 88u;
constexpr uint16_t kSpvOpImageFetch = 95u;
constexpr uint16_t kSpvOpImageRead = 98u;
constexpr uint16_t kSpvOpImageWrite = 99u;
constexpr uint16_t kSpvOpImage = 100u;
constexpr uint16_t kSpvOpImageQuerySizeLod = 103u;
constexpr uint16_t kSpvOpImageQuerySize = 104u;
constexpr uint16_t kSpvOpConvertFToU = 109u;
constexpr uint16_t kSpvOpConvertFToS = 110u;
constexpr uint16_t kSpvOpConvertSToF = 111u;
constexpr uint16_t kSpvOpConvertUToF = 112u;
constexpr uint16_t kSpvOpUConvert = 113u;
constexpr uint16_t kSpvOpSConvert = 114u;
constexpr uint16_t kSpvOpFConvert = 115u;
constexpr uint16_t kSpvOpBitcast = 124u;
constexpr uint16_t kSpvOpSNegate = 126u;
constexpr uint16_t kSpvOpFNegate = 127u;
constexpr uint16_t kSpvOpIAdd = 128u;
constexpr uint16_t kSpvOpFAdd = 129u;
constexpr uint16_t kSpvOpISub = 130u;
constexpr uint16_t kSpvOpFSub = 131u;
constexpr uint16_t kSpvOpIMul = 132u;
constexpr uint16_t kSpvOpFMul = 133u;
constexpr uint16_t kSpvOpUDiv = 134u;
constexpr uint16_t kSpvOpSDiv = 135u;
constexpr uint16_t kSpvOpFDiv = 136u;
constexpr uint16_t kSpvOpUMod = 137u;
constexpr uint16_t kSpvOpSRem = 138u;
constexpr uint16_t kSpvOpSMod = 139u;
constexpr uint16_t kSpvOpFRem = 140u;
constexpr uint16_t kSpvOpFMod = 141u;
constexpr uint16_t kSpvOpVectorTimesScalar = 142u;
constexpr uint16_t kSpvOpMatrixTimesScalar = 143u;
constexpr uint16_t kSpvOpVectorTimesMatrix = 144u;
constexpr uint16_t kSpvOpMatrixTimesVector = 145u;
constexpr uint16_t kSpvOpMatrixTimesMatrix = 146u;
constexpr uint16_t kSpvOpDot = 148u;
constexpr uint16_t kSpvOpAny = 154u;
constexpr uint16_t kSpvOpAll = 155u;
constexpr uint16_t kSpvOpIsNan = 156u;
constexpr uint16_t kSpvOpIsInf = 157u;
constexpr uint16_t kSpvOpLogicalEqual = 164u;
constexpr uint16_t kSpvOpLogicalNotEqual = 165u;
constexpr uint16_t kSpvOpLogicalOr = 166u;
constexpr uint16_t kSpvOpLogicalAnd = 167u;
constexpr uint16_t kSpvOpLogicalNot = 168u;
constexpr uint16_t kSpvOpSelect = 169u;
constexpr uint16_t kSpvOpIEqual = 170u;
constexpr uint16_t kSpvOpINotEqual = 171u;
constexpr uint16_t kSpvOpUGreaterThan = 172u;
constexpr uint16_t kSpvOpSGreaterThan = 173u;
constexpr uint16_t kSpvOpUGreaterThanEqual = 174u;
constexpr uint16_t kSpvOpSGreaterThanEqual = 175u;
constexpr uint16_t kSpvOpULessThan = 176u;
constexpr uint16_t kSpvOpSLessThan = 177u;
constexpr uint16_t kSpvOpULessThanEqual = 178u;
constexpr uint16_t kSpvOpSLessThanEqual = 179u;
constexpr uint16_t kSpvOpFOrdEqual = 180u;
constexpr uint16_t kSpvOpFUnordEqual = 181u;
constexpr uint16_t kSpvOpFOrdNotEqual = 182u;
constexpr uint16_t kSpvOpFUnordNotEqual = 183u;
constexpr uint16_t kSpvOpFOrdLessThan = 184u;
constexpr uint16_t kSpvOpFUnordLessThan = 185u;
constexpr uint16_t kSpvOpFOrdGreaterThan = 186u;
constexpr uint16_t kSpvOpFUnordGreaterThan = 187u;
constexpr uint16_t kSpvOpFOrdLessThanEqual = 188u;
constexpr uint16_t kSpvOpFUnordLessThanEqual = 189u;
constexpr uint16_t kSpvOpFOrdGreaterThanEqual = 190u;
constexpr uint16_t kSpvOpFUnordGreaterThanEqual = 191u;
constexpr uint16_t kSpvOpShiftRightLogical = 194u;
constexpr uint16_t kSpvOpShiftRightArithmetic = 195u;
constexpr uint16_t kSpvOpShiftLeftLogical = 196u;
constexpr uint16_t kSpvOpBitwiseOr = 197u;
constexpr uint16_t kSpvOpBitwiseXor = 198u;
constexpr uint16_t kSpvOpBitwiseAnd = 199u;
constexpr uint16_t kSpvOpNot = 200u;
constexpr uint16_t kSpvOpBitFieldInsert = 201u;
constexpr uint16_t kSpvOpBitFieldSExtract = 202u;
constexpr uint16_t kSpvOpBitFieldUExtract = 203u;
constexpr uint16_t kSpvOpDPdx = 207u;
constexpr uint16_t kSpvOpDPdy = 208u;
constexpr uint16_t kSpvOpFwidth = 209u;
constexpr uint16_t kSpvOpControlBarrier = 224u;
constexpr uint16_t kSpvOpMemoryBarrier = 225u;
constexpr uint16_t kSpvOpAtomicExchange = 229u;
constexpr uint16_t kSpvOpAtomicIAdd = 234u;
constexpr uint16_t kSpvOpAtomicISub = 235u;
constexpr uint16_t kSpvOpAtomicSMin = 236u;
constexpr uint16_t kSpvOpAtomicUMin = 237u;
constexpr uint16_t kSpvOpAtomicSMax = 238u;
constexpr uint16_t kSpvOpAtomicUMax = 239u;
constexpr uint16_t kSpvOpAtomicAnd = 240u;
constexpr uint16_t kSpvOpAtomicOr = 241u;
constexpr uint16_t kSpvOpAtomicXor = 242u;
constexpr uint16_t kSpvOpPhi = 245u;
constexpr uint16_t kSpvOpLoopMerge = 246u;
constexpr uint16_t kSpvOpSelectionMerge = 247u;
constexpr uint16_t kSpvOpLabel = 248u;
constexpr uint16_t kSpvOpBranch = 249u;
constexpr uint16_t kSpvOpBranchConditional = 250u;
constexpr uint16_t kSpvOpSwitch = 251u;
constexpr uint16_t kSpvOpKill = 252u;
constexpr uint16_t kSpvOpReturn = 253u;
constexpr uint16_t kSpvOpReturnValue = 254u;
constexpr uint16_t kSpvOpUnreachable = 255u;
constexpr uint16_t kSpvOpCopyLogical = 400u;
constexpr uint16_t kSpvOpTerminateInvocation = 4416u;
constexpr uint16_t kSpvOpTypeAccelerationStructureKHR = 5341u;
constexpr uint16_t kSpvOpDemoteToHelperInvocation = 5380u;

// Decorations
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

// Storage classes
constexpr uint32_t kScUniformConstant = 0u;
constexpr uint32_t kScInput = 1u;
constexpr uint32_t kScUniform = 2u;
constexpr uint32_t kScOutput = 3u;
constexpr uint32_t kScWorkgroup = 4u;
constexpr uint32_t kScPrivate = 6u;
constexpr uint32_t kScPushConstant = 9u;
constexpr uint32_t kScStorageBuffer = 12u;

// BuiltIns
constexpr uint32_t kBiPosition = 0u;
constexpr uint32_t kBiPointSize = 1u;
constexpr uint32_t kBiVertexId = 5u;
constexpr uint32_t kBiInstanceId = 6u;
constexpr uint32_t kBiFragCoord = 15u;
constexpr uint32_t kBiFrontFacing = 17u;
constexpr uint32_t kBiWorkgroupId = 26u;
constexpr uint32_t kBiLocalInvocationId = 27u;
constexpr uint32_t kBiGlobalInvocationId = 28u;
constexpr uint32_t kBiLocalInvocationIndex = 29u;
constexpr uint32_t kBiVertexIndex = 42u;
constexpr uint32_t kBiInstanceIndex = 43u;

// Execution models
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

[[nodiscard]] constexpr uint64_t member_key(uint32_t struct_id, uint32_t member_idx) noexcept {
    return (static_cast<uint64_t>(struct_id) << 32u) | static_cast<uint64_t>(member_idx);
}

std::string read_spv_string(std::span<const uint32_t> words, size_t start_word, size_t max_words) {
    std::string out;
    for (size_t i = start_word; i < max_words; ++i) {
        const uint32_t w = words[i];
        for (int b = 0; b < 4; ++b) {
            const char c = static_cast<char>((w >> (b * 8)) & 0xFFu);
            if (c == '\0') return out;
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
        if (std::isalnum(uc) || c == '_') out.push_back(c);
        else out.push_back('_');
    }
    if (out.empty()) out = std::string(fallback);
    if (std::isdigit(static_cast<unsigned char>(out.front()))) out.insert(out.begin(), '_');
    // Avoid reserved keywords across GLSL / HLSL / MSL / WGSL
    static constexpr std::string_view kReserved[] = {
        "in", "out", "uniform", "buffer", "struct", "fn", "var", "let", "const",
        "sample", "texture", "sampler", "half", "input", "output", "point",
        "line", "matrix", "vector", "min", "max", "clamp", "mix", "lerp",
        "step", "smoothstep", "fract", "frac", "mod", "abs", "sign", "floor",
        "ceil", "round", "trunc", "pow", "exp", "log", "sqrt", "sin", "cos",
        "tan", "dot", "cross", "normalize", "length", "reflect", "refract",
        "transpose", "inverse", "determinant", "select", "discard", "loop",
        "switch", "case", "default", "break", "continue", "return", "if", "else",
        "for", "while", "do", "true", "false", "void", "bool", "int", "uint",
        "float", "double", "main"
    };
    for (std::string_view kw : kReserved) {
        if (out == kw) {
            out.push_back('_');
            break;
        }
    }
    return out;
}

std::string make_unique_ident(std::string base,
                              uint32_t set_idx,
                              uint32_t binding_idx,
                              size_t ordinal,
                              std::unordered_set<std::string>& used) {
    if (used.insert(base).second) return base;
    std::string with_sb = std::format("{}_s{}_b{}", base, set_idx, binding_idx);
    if (used.insert(with_sb).second) return with_sb;
    std::string with_ord = std::format("{}_{}", with_sb, ordinal);
    uint32_t salt = 0u;
    while (!used.insert(with_ord).second) {
        with_ord = std::format("{}_{}_{}", base, ordinal, ++salt);
    }
    return with_ord;
}

std::string format_float_lit(float f, ShaderTargetLanguage lang) {
    if (!std::isfinite(f)) return (lang == ShaderTargetLanguage::Wgsl) ? "0.0" : "0.0";
    std::string s = std::format("{:.9g}", f);
    if (s.find('.') == std::string::npos && s.find('e') == std::string::npos && s.find('E') == std::string::npos) {
        s += ".0";
    }
    return s;
}

// ============================================================================
// Parsed SPIR-V Module Representation
// ============================================================================
struct SpvTypeInfo {
    uint16_t opcode = 0u;
    uint32_t sub_type = 0u;       // Vector comp, Matrix col, Array elem, Pointer pointee, Image sampled type
    uint32_t count = 0u;          // Vector comp count, Matrix col count, Int/Float width, Array len_id
    uint32_t signedness = 0u;     // Int signedness
    uint32_t storage_class = 0u;  // Pointer storage class
    uint32_t image_dim = 1u;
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
    uint32_t builtin = UINT32_MAX;
    bool is_block = false;
    bool is_buffer_block = false;
    bool is_non_writable = false;
    bool is_non_readable = false;
    bool is_flat = false;
};

struct SpvConstInfo {
    uint16_t opcode = 0u; // ConstantTrue, ConstantFalse, Constant, ConstantComposite, ConstantNull, Undef
    uint32_t type_id = 0u;
    uint32_t raw_u32 = 0u;
    std::vector<uint32_t> constituents;
};

struct SpvVarInfo {
    uint32_t result_id = 0u;
    uint32_t ptr_type_id = 0u;
    uint32_t storage_class = 0u;
    uint32_t init_id = 0u;
};

struct SpvInsn {
    uint16_t opcode = 0u;
    std::vector<uint32_t> ops; // words[1..word_count-1]
};

struct SpvBasicBlock {
    uint32_t label_id = 0u;
    std::vector<SpvInsn> phis;
    std::vector<SpvInsn> insns; // non-phi, non-merge, non-terminator
    bool has_selection_merge = false;
    uint32_t selection_merge_id = 0u;
    bool has_loop_merge = false;
    uint32_t loop_merge_id = 0u;
    uint32_t loop_continue_id = 0u;
    SpvInsn terminator{};
};

struct SpvFunction {
    uint32_t result_id = 0u;
    uint32_t return_type_id = 0u;
    uint32_t func_type_id = 0u;
    std::vector<std::pair<uint32_t, uint32_t>> params; // (type_id, param_id)
    std::vector<SpvVarInfo> local_vars;
    std::vector<SpvBasicBlock> blocks;
    std::unordered_map<uint32_t, size_t> block_index;
};

struct SpvModule {
    uint32_t version_major = 1u;
    uint32_t version_minor = 0u;
    uint32_t generator_id = 0u;
    uint32_t id_bound = 0u;
    ShaderStage stage = ShaderStage::Unknown;
    uint32_t entry_func_id = 0u;
    std::string entry_point = "main";
    uint32_t local_size[3]{1u, 1u, 1u};
    std::vector<uint32_t> capabilities;
    std::unordered_set<uint32_t> entry_interface_ids;
    std::unordered_map<uint32_t, std::string> ext_imports;
    std::unordered_map<uint32_t, std::string> names;
    std::unordered_map<uint64_t, std::string> member_names;
    std::unordered_map<uint64_t, uint32_t> member_offsets;
    std::unordered_map<uint64_t, uint32_t> member_builtins;
    std::unordered_map<uint32_t, SpvDecorations> decorations;
    std::unordered_map<uint32_t, SpvTypeInfo> types;
    std::unordered_map<uint32_t, SpvConstInfo> constants;
    std::vector<SpvVarInfo> global_vars;
    std::unordered_map<uint32_t, SpvVarInfo> var_by_id;
    std::vector<SpvFunction> functions;
    std::unordered_map<uint32_t, size_t> func_index;

    // Canonical struct type names & member names populated during struct analysis
    std::unordered_map<uint32_t, std::string> struct_type_names;
    std::unordered_map<uint64_t, std::string> clean_member_names;
    std::vector<uint32_t> ordered_value_struct_ids;
    std::unordered_set<uint32_t> interface_block_struct_ids;
};

uint32_t estimate_type_size_bytes(const SpirvTypeDesc& td,
                                  const std::unordered_map<std::string, uint32_t>* struct_sizes = nullptr) noexcept {
    if (td.array_size == 0u) return 0u;
    if (td.scalar == SpirvScalarKind::Struct) {
        uint32_t base = 16u;
        if (struct_sizes) {
            if (auto it = struct_sizes->find(td.struct_name); it != struct_sizes->end() && it->second > 0u) {
                base = it->second;
            }
        }
        return base * std::max<uint32_t>(td.array_size, 1u);
    }
    const uint32_t scalar_bytes = std::max<uint32_t>(td.bit_width / 8u, 4u);
    const uint32_t vec_bytes = td.vector_size * scalar_bytes;
    const uint32_t elem_bytes = (td.matrix_cols > 1u)
        ? (td.matrix_cols * std::max<uint32_t>(vec_bytes, 16u))
        : vec_bytes;
    return elem_bytes * std::max<uint32_t>(td.array_size, 1u);
}

uint32_t resolve_const_u32(const SpvModule& mod, uint32_t id, uint32_t fallback = 1u) noexcept {
    auto it = mod.constants.find(id);
    if (it != mod.constants.end() && it->second.opcode == kSpvOpConstant) {
        return it->second.raw_u32;
    }
    return fallback;
}

SpirvTypeDesc resolve_type_desc_impl(const SpvModule& mod, uint32_t type_id, int depth) {
    SpirvTypeDesc out{};
    if (depth > 32) return out;
    auto it = mod.types.find(type_id);
    if (it == mod.types.end()) return out;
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
            out = resolve_type_desc_impl(mod, t.sub_type, depth + 1);
            out.vector_size = std::clamp(t.count, 1u, 4u);
            return out;
        }
        case kSpvOpTypeMatrix: {
            out = resolve_type_desc_impl(mod, t.sub_type, depth + 1);
            out.matrix_cols = std::clamp(t.count, 1u, 4u);
            return out;
        }
        case kSpvOpTypeArray: {
            out = resolve_type_desc_impl(mod, t.sub_type, depth + 1);
            const uint32_t len = resolve_const_u32(mod, t.count, 1u);
            out.array_size = std::max<uint32_t>(len, 1u);
            return out;
        }
        case kSpvOpTypeRuntimeArray: {
            out = resolve_type_desc_impl(mod, t.sub_type, depth + 1);
            out.array_size = 0u;
            return out;
        }
        case kSpvOpTypePointer:
            return resolve_type_desc_impl(mod, t.sub_type, depth + 1);
        case kSpvOpTypeStruct: {
            out.scalar = SpirvScalarKind::Struct;
            if (auto sit = mod.struct_type_names.find(type_id); sit != mod.struct_type_names.end()) {
                out.struct_name = sit->second;
            } else if (auto nit = mod.names.find(type_id); nit != mod.names.end() && !nit->second.empty()) {
                out.struct_name = sanitize_ident(nit->second, std::format("Struct_{}", type_id));
            } else {
                out.struct_name = std::format("Struct_{}", type_id);
            }
            return out;
        }
        default:
            return out;
    }
}

SpirvTypeDesc resolve_type_desc(const SpvModule& mod, uint32_t type_id) {
    return resolve_type_desc_impl(mod, type_id, 0);
}

bool is_builtin_struct(const SpvModule& mod, uint32_t struct_id) noexcept {
    if (auto dit = mod.decorations.find(struct_id); dit != mod.decorations.end() && dit->second.is_builtin) {
        return true;
    }
    auto tit = mod.types.find(struct_id);
    if (tit == mod.types.end() || tit->second.opcode != kSpvOpTypeStruct) return false;
    for (uint32_t mi = 0u; mi < static_cast<uint32_t>(tit->second.members.size()); ++mi) {
        if (mod.member_builtins.contains(member_key(struct_id, mi))) {
            return true;
        }
    }
    return false;
}

// ============================================================================
// Target Type Formatters (Real Typed Structs — Zero Placeholder vec4!)
// ============================================================================
std::string format_glsl_type(const SpirvTypeDesc& td) {
    if (td.scalar == SpirvScalarKind::Struct) {
        return td.struct_name.empty() ? "vec4" : td.struct_name;
    }
    if (td.matrix_cols > 1u) {
        if (td.matrix_cols == td.vector_size) return std::format("mat{}", td.matrix_cols);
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
        case SpirvScalarKind::Void:  return "void";
        case SpirvScalarKind::Bool:  return "bool";
        case SpirvScalarKind::Int:   return "int";
        case SpirvScalarKind::UInt:  return "uint";
        case SpirvScalarKind::Float: return (td.bit_width == 64u) ? "double" : "float";
        default: return "float";
    }
}

std::string format_hlsl_type(const SpirvTypeDesc& td) {
    if (td.scalar == SpirvScalarKind::Struct) {
        return td.struct_name.empty() ? "float4" : td.struct_name;
    }
    if (td.matrix_cols > 1u) {
        return std::format("float{}x{}", td.vector_size, td.matrix_cols);
    }
    const char* base = "float";
    switch (td.scalar) {
        case SpirvScalarKind::Void: return "void";
        case SpirvScalarKind::Bool: base = "bool"; break;
        case SpirvScalarKind::Int:  base = "int"; break;
        case SpirvScalarKind::UInt: base = "uint"; break;
        default:                    base = "float"; break;
    }
    if (td.vector_size > 1u) return std::format("{}{}", base, td.vector_size);
    return base;
}

std::string format_msl_type(const SpirvTypeDesc& td) {
    if (td.scalar == SpirvScalarKind::Struct) {
        return td.struct_name.empty() ? "float4" : td.struct_name;
    }
    if (td.matrix_cols > 1u) {
        return std::format("float{}x{}", td.matrix_cols, td.vector_size);
    }
    const char* base = "float";
    switch (td.scalar) {
        case SpirvScalarKind::Void: return "void";
        case SpirvScalarKind::Bool: base = "bool"; break;
        case SpirvScalarKind::Int:  base = "int"; break;
        case SpirvScalarKind::UInt: base = "uint"; break;
        default:                    base = "float"; break;
    }
    if (td.vector_size > 1u) return std::format("{}{}", base, td.vector_size);
    return base;
}

std::string format_wgsl_type(const SpirvTypeDesc& td) {
    if (td.scalar == SpirvScalarKind::Struct) {
        return td.struct_name.empty() ? "vec4<f32>" : td.struct_name;
    }
    if (td.matrix_cols > 1u) {
        return std::format("mat{}x{}<f32>", td.matrix_cols, td.vector_size);
    }
    const char* base = "f32";
    switch (td.scalar) {
        case SpirvScalarKind::Void: return "void";
        case SpirvScalarKind::Bool: base = "bool"; break;
        case SpirvScalarKind::Int:  base = "i32"; break;
        case SpirvScalarKind::UInt: base = "u32"; break;
        default:                    base = "f32"; break;
    }
    if (td.vector_size > 1u) return std::format("vec{}<{}>", td.vector_size, base);
    return base;
}

std::string format_target_type(ShaderTargetLanguage lang, const SpirvTypeDesc& td) {
    switch (lang) {
        case ShaderTargetLanguage::Glsl460: return format_glsl_type(td);
        case ShaderTargetLanguage::HlslSm6: return format_hlsl_type(td);
        case ShaderTargetLanguage::Msl23:   return format_msl_type(td);
        case ShaderTargetLanguage::Wgsl:    return format_wgsl_type(td);
    }
    return format_glsl_type(td);
}

std::string format_target_var_decl(ShaderTargetLanguage lang,
                                   const SpirvTypeDesc& td,
                                   std::string_view name) {
    const std::string base = format_target_type(lang, td);
    if (lang == ShaderTargetLanguage::Wgsl) {
        if (td.array_size == 0u) return std::format("var {}: array<{}>", name, base);
        if (td.array_size > 1u) return std::format("var {}: array<{}, {}>", name, base, td.array_size);
        return std::format("var {}: {}", name, base);
    }
    if (td.array_size > 1u) return std::format("{} {}[{}]", base, name, td.array_size);
    return std::format("{} {}", base, name);
}

std::string format_zero_value(ShaderTargetLanguage lang, const SpirvTypeDesc& td) {
    if (td.array_size > 1u) {
        if (lang == ShaderTargetLanguage::Wgsl) {
            return std::format("array<{}, {}>()", format_wgsl_type(td), td.array_size);
        }
        return std::format("({})0", format_target_type(lang, td));
    }
    if (td.scalar == SpirvScalarKind::Struct) {
        const std::string t = format_target_type(lang, td);
        if (lang == ShaderTargetLanguage::HlslSm6) return std::format("({})0", t);
        if (lang == ShaderTargetLanguage::Msl23) return std::format("{}{{}}", t);
        return std::format("{}()", t);
    }
    if (td.matrix_cols > 1u || td.vector_size > 1u) {
        const std::string t = format_target_type(lang, td);
        if (lang == ShaderTargetLanguage::HlslSm6) return std::format("({})0", t);
        if (lang == ShaderTargetLanguage::Wgsl) return std::format("{}()", t);
        if (td.scalar == SpirvScalarKind::UInt) return std::format("{}(0u)", t);
        if (td.scalar == SpirvScalarKind::Int) return std::format("{}(0)", t);
        if (td.scalar == SpirvScalarKind::Bool) return std::format("{}(false)", t);
        return std::format("{}(0.0)", t);
    }
    switch (td.scalar) {
        case SpirvScalarKind::Bool: return "false";
        case SpirvScalarKind::Int:  return "0";
        case SpirvScalarKind::UInt: return "0u";
        default:                    return "0.0";
    }
}

struct GlslImageFormatMeta {
    const char* qualifier;
    SpirvScalarKind scalar_kind;
};

GlslImageFormatMeta resolve_spv_image_format(uint32_t spv_fmt, SpirvScalarKind fallback_scalar) noexcept {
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

const char* msl_texel_scalar(SpirvScalarKind scalar) noexcept {
    if (scalar == SpirvScalarKind::UInt) return "uint";
    return scalar == SpirvScalarKind::Int ? "int" : "float";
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

void emit_struct_defs(std::ostringstream& ss,
                      ShaderTargetLanguage lang,
                      const std::vector<SpirvStructDef>& defs) {
    for (const SpirvStructDef& sd : defs) {
        ss << "struct " << sd.name << " {\n";
        if (sd.members.empty()) {
            if (lang == ShaderTargetLanguage::Wgsl) ss << "    _pad: u32,\n";
            else ss << "    uint _pad;\n";
        } else {
            for (size_t i = 0u; i < sd.members.size(); ++i) {
                const SpirvStructMember& m = sd.members[i];
                const std::string mn = sanitize_ident(m.name, std::format("m_{}", i));
                if (lang == ShaderTargetLanguage::Wgsl) {
                    if (m.type.array_size == 0u) {
                        ss << "    " << mn << ": array<" << format_wgsl_type(m.type) << ">,\n";
                    } else if (m.type.array_size > 1u) {
                        ss << "    " << mn << ": array<" << format_wgsl_type(m.type) << ", " << m.type.array_size << ">,\n";
                    } else {
                        ss << "    " << mn << ": " << format_wgsl_type(m.type) << ",\n";
                    }
                } else {
                    ss << "    " << format_target_type(lang, m.type) << " " << mn;
                    if (m.type.array_size > 1u) ss << "[" << m.type.array_size << "]";
                    ss << ";\n";
                }
            }
        }
        ss << "};\n\n";
    }
}

// ============================================================================
// Full SPIR-V Module Parser (Header + Reflection + Struct DAG + Functions/CFG)
// ============================================================================
Result<SpvModule> parse_spirv_module(std::span<const uint32_t> spv_words) {
    if (spv_words.size() < 5u) {
        return std::unexpected(make_error(ErrorCode::ValidationError, "SPIR-V binary shorter than 5-word header"));
    }
    if (spv_words[0] != ShaderCrossCompiler::kSpirvMagic) {
        return std::unexpected(make_error(ErrorCode::ValidationError,
                                          std::format("Invalid SPIR-V magic: 0x{:08X}", spv_words[0])));
    }

    SpvModule mod{};
    mod.version_major = (spv_words[1] >> 16u) & 0xFFu;
    mod.version_minor = (spv_words[1] >> 8u) & 0xFFu;
    mod.generator_id = spv_words[2];
    mod.id_bound = spv_words[3];

    SpvFunction* cur_func = nullptr;
    SpvBasicBlock* cur_bb = nullptr;
    bool next_has_sel_merge = false;
    uint32_t next_sel_merge_id = 0u;
    bool next_has_loop_merge = false;
    uint32_t next_loop_merge_id = 0u;
    uint32_t next_loop_cont_id = 0u;

    size_t cursor = 5u;
    while (cursor < spv_words.size()) {
        const uint32_t hdr = spv_words[cursor];
        const uint16_t wc = static_cast<uint16_t>(hdr >> 16u);
        const uint16_t op = static_cast<uint16_t>(hdr & 0xFFFFu);
        if (wc == 0u || cursor + wc > spv_words.size()) {
            return std::unexpected(make_error(ErrorCode::ValidationError,
                                              std::format("Truncated SPIR-V instruction at word {}", cursor)));
        }
        const std::span<const uint32_t> insn = spv_words.subspan(cursor, wc);
        cursor += wc;

        if (cur_func != nullptr) {
            if (op == kSpvOpFunctionEnd) {
                cur_func = nullptr;
                cur_bb = nullptr;
                continue;
            }
            if (op == kSpvOpFunctionParameter && wc >= 3u) {
                cur_func->params.emplace_back(insn[1], insn[2]);
                continue;
            }
            if (op == kSpvOpLabel) {
                if (wc < 2u) {
                    return std::unexpected(make_error(ErrorCode::ValidationError, "Malformed SPIR-V OpLabel (missing label id)"));
                }
                SpvBasicBlock bb{};
                bb.label_id = insn[1];
                cur_func->block_index[bb.label_id] = cur_func->blocks.size();
                cur_func->blocks.push_back(std::move(bb));
                cur_bb = &cur_func->blocks.back();
                next_has_sel_merge = false;
                next_has_loop_merge = false;
                continue;
            }
            if (cur_bb == nullptr) continue;
            if (op == kSpvOpVariable) {
                if (wc < 4u) {
                    return std::unexpected(make_error(ErrorCode::ValidationError, "Malformed SPIR-V local OpVariable"));
                }
                SpvVarInfo lv{insn[2], insn[1], insn[3], (wc >= 5u ? insn[4] : 0u)};
                cur_func->local_vars.push_back(lv);
                mod.var_by_id[lv.result_id] = lv;
                continue;
            }
            if (op == kSpvOpSelectionMerge) {
                if (wc < 3u) {
                    return std::unexpected(make_error(ErrorCode::ValidationError, "Malformed SPIR-V OpSelectionMerge"));
                }
                next_has_sel_merge = true;
                next_sel_merge_id = insn[1];
                continue;
            }
            if (op == kSpvOpLoopMerge) {
                if (wc < 4u) {
                    return std::unexpected(make_error(ErrorCode::ValidationError, "Malformed SPIR-V OpLoopMerge"));
                }
                next_has_loop_merge = true;
                next_loop_merge_id = insn[1];
                next_loop_cont_id = insn[2];
                continue;
            }
            SpvInsn si{};
            si.opcode = op;
            if (wc > 1u) si.ops.assign(insn.begin() + 1, insn.end());

            // Validate minimum operand counts for all translated SPIR-V instructions (prevents OOB reads on corrupt binaries)
            auto min_ops_for = [](uint16_t opc) noexcept -> size_t {
                switch (opc) {
                    case kSpvOpStore: return 2u;
                    case kSpvOpImageWrite: return 3u;
                    case kSpvOpLoad:
                    case kSpvOpAccessChain:
                    case kSpvOpInBoundsAccessChain:
                    case kSpvOpImage:
                    case kSpvOpCopyObject:
                    case kSpvOpCopyLogical:
                    case kSpvOpImageQuerySize:
                    case kSpvOpCompositeExtract:
                    case kSpvOpTranspose:
                    case kSpvOpConvertFToU: case kSpvOpConvertFToS: case kSpvOpConvertSToF: case kSpvOpConvertUToF:
                    case kSpvOpUConvert: case kSpvOpSConvert: case kSpvOpFConvert:
                    case kSpvOpBitcast:
                    case kSpvOpSNegate: case kSpvOpFNegate:
                    case kSpvOpAny: case kSpvOpAll: case kSpvOpIsNan: case kSpvOpIsInf:
                    case kSpvOpLogicalNot: case kSpvOpNot:
                    case kSpvOpDPdx: case kSpvOpDPdy: case kSpvOpFwidth:
                        return 3u;
                    case kSpvOpSampledImage:
                    case kSpvOpImageTexelPointer:
                    case kSpvOpImageQuerySizeLod:
                    case kSpvOpImageSampleImplicitLod:
                    case kSpvOpImageFetch: case kSpvOpImageRead:
                    case kSpvOpExtInst:
                    case kSpvOpCompositeInsert:
                    case kSpvOpVectorShuffle:
                    case kSpvOpVectorExtractDynamic:
                    case kSpvOpIAdd: case kSpvOpFAdd: case kSpvOpISub: case kSpvOpFSub:
                    case kSpvOpIMul: case kSpvOpFMul:
                    case kSpvOpUDiv: case kSpvOpSDiv: case kSpvOpFDiv:
                    case kSpvOpUMod: case kSpvOpSRem: case kSpvOpSMod: case kSpvOpFRem: case kSpvOpFMod:
                    case kSpvOpVectorTimesScalar: case kSpvOpMatrixTimesScalar:
                    case kSpvOpVectorTimesMatrix: case kSpvOpMatrixTimesVector: case kSpvOpMatrixTimesMatrix:
                    case kSpvOpDot:
                    case kSpvOpLogicalEqual: case kSpvOpLogicalNotEqual: case kSpvOpLogicalOr: case kSpvOpLogicalAnd:
                    case kSpvOpIEqual: case kSpvOpINotEqual:
                    case kSpvOpUGreaterThan: case kSpvOpSGreaterThan:
                    case kSpvOpUGreaterThanEqual: case kSpvOpSGreaterThanEqual:
                    case kSpvOpULessThan: case kSpvOpSLessThan:
                    case kSpvOpULessThanEqual: case kSpvOpSLessThanEqual:
                    case kSpvOpFOrdEqual: case kSpvOpFUnordEqual: case kSpvOpFOrdNotEqual: case kSpvOpFUnordNotEqual:
                    case kSpvOpFOrdLessThan: case kSpvOpFUnordLessThan: case kSpvOpFOrdGreaterThan: case kSpvOpFUnordGreaterThan:
                    case kSpvOpFOrdLessThanEqual: case kSpvOpFUnordLessThanEqual:
                    case kSpvOpFOrdGreaterThanEqual: case kSpvOpFUnordGreaterThanEqual:
                    case kSpvOpShiftRightLogical: case kSpvOpShiftRightArithmetic: case kSpvOpShiftLeftLogical:
                    case kSpvOpBitwiseOr: case kSpvOpBitwiseXor: case kSpvOpBitwiseAnd:
                        return 4u;
                    case kSpvOpSelect:
                    case kSpvOpBitFieldUExtract: case kSpvOpBitFieldSExtract:
                        return 5u;
                    case kSpvOpImageSampleExplicitLod:
                    case kSpvOpBitFieldInsert:
                    case kSpvOpAtomicExchange: case kSpvOpAtomicIAdd: case kSpvOpAtomicISub:
                    case kSpvOpAtomicSMin: case kSpvOpAtomicUMin: case kSpvOpAtomicSMax: case kSpvOpAtomicUMax:
                    case kSpvOpAtomicAnd: case kSpvOpAtomicOr: case kSpvOpAtomicXor:
                        return 6u;
                    case kSpvOpCompositeConstruct:
                    case kSpvOpPhi:
                    case kSpvOpSwitch:
                        return 2u;
                    case kSpvOpBranch:
                    case kSpvOpReturnValue:
                        return 1u;
                    case kSpvOpBranchConditional:
                        return 3u;
                    default:
                        return 0u;
                }
            };
            const size_t req_ops = min_ops_for(op);
            if (si.ops.size() < req_ops) {
                return std::unexpected(make_error(
                    ErrorCode::ValidationError,
                    std::format("Malformed SPIR-V instruction opcode {} has {} operands (requires >= {})",
                                op, si.ops.size(), req_ops)));
            }
            if ((op == kSpvOpPhi || op == kSpvOpSwitch) && ((si.ops.size() - 2u) % 2u != 0u)) {
                return std::unexpected(make_error(
                    ErrorCode::ValidationError,
                    std::format("Malformed SPIR-V instruction opcode {} has odd pair operand count", op)));
            }

            if (op == kSpvOpPhi) {
                cur_bb->phis.push_back(std::move(si));
            } else if (op == kSpvOpBranch || op == kSpvOpBranchConditional || op == kSpvOpSwitch ||
                       op == kSpvOpReturn || op == kSpvOpReturnValue || op == kSpvOpKill ||
                       op == kSpvOpTerminateInvocation || op == kSpvOpUnreachable) {
                if (next_has_sel_merge) {
                    cur_bb->has_selection_merge = true;
                    cur_bb->selection_merge_id = next_sel_merge_id;
                    next_has_sel_merge = false;
                }
                if (next_has_loop_merge) {
                    cur_bb->has_loop_merge = true;
                    cur_bb->loop_merge_id = next_loop_merge_id;
                    cur_bb->loop_continue_id = next_loop_cont_id;
                    next_has_loop_merge = false;
                }
                cur_bb->terminator = std::move(si);
            } else {
                cur_bb->insns.push_back(std::move(si));
            }
            continue;
        }

        switch (op) {
            case kSpvOpCapability:
                if (wc >= 2u) mod.capabilities.push_back(insn[1]);
                break;
            case kSpvOpExtInstImport:
                if (wc >= 3u) mod.ext_imports[insn[1]] = read_spv_string(insn, 2u, wc);
                break;
            case kSpvOpEntryPoint:
                if (wc >= 4u) {
                    mod.stage = execution_model_to_stage(insn[1]);
                    mod.entry_func_id = insn[2];
                    mod.entry_point = read_spv_string(insn, 3u, wc);
                    const size_t name_words = (mod.entry_point.size() / 4u) + 1u;
                    for (size_t i = 3u + name_words; i < wc; ++i) {
                        mod.entry_interface_ids.insert(insn[i]);
                    }
                }
                break;
            case kSpvOpExecutionMode:
                if (wc >= 6u && insn[2] == kExecModeLocalSize) {
                    mod.local_size[0] = std::max<uint32_t>(1u, insn[3]);
                    mod.local_size[1] = std::max<uint32_t>(1u, insn[4]);
                    mod.local_size[2] = std::max<uint32_t>(1u, insn[5]);
                }
                break;
            case kSpvOpName:
                if (wc >= 3u) mod.names[insn[1]] = read_spv_string(insn, 2u, wc);
                break;
            case kSpvOpMemberName:
                if (wc >= 4u) mod.member_names[member_key(insn[1], insn[2])] = read_spv_string(insn, 3u, wc);
                break;
            case kSpvOpDecorate:
                if (wc >= 3u) {
                    auto& dec = mod.decorations[insn[1]];
                    switch (insn[2]) {
                        case kDecBlock:       dec.is_block = true; break;
                        case kDecBufferBlock: dec.is_buffer_block = true; break;
                        case kDecBuiltIn:
                            dec.is_builtin = true;
                            if (wc >= 4u) dec.builtin = insn[3];
                            break;
                        case kDecFlat:        dec.is_flat = true; break;
                        case kDecNonWritable: dec.is_non_writable = true; break;
                        case kDecNonReadable: dec.is_non_readable = true; break;
                        case kDecLocation:
                            if (wc >= 4u) { dec.has_location = true; dec.location = insn[3]; }
                            break;
                        case kDecBinding:
                            if (wc >= 4u) { dec.has_binding = true; dec.binding = insn[3]; }
                            break;
                        case kDecDescriptorSet:
                            if (wc >= 4u) { dec.has_set = true; dec.set = insn[3]; }
                            break;
                        default: break;
                    }
                }
                break;
            case kSpvOpMemberDecorate:
                if (wc >= 5u) {
                    if (insn[3] == kDecOffset) {
                        mod.member_offsets[member_key(insn[1], insn[2])] = insn[4];
                    } else if (insn[3] == kDecBuiltIn) {
                        mod.member_builtins[member_key(insn[1], insn[2])] = insn[4];
                    }
                }
                break;
            case kSpvOpTypeVoid:
            case kSpvOpTypeBool:
            case kSpvOpTypeSampler:
            case kSpvOpTypeAccelerationStructureKHR:
                if (wc >= 2u) {
                    SpvTypeInfo ti{};
                    ti.opcode = op;
                    mod.types[insn[1]] = ti;
                }
                break;
            case kSpvOpTypeInt:
                if (wc >= 4u) {
                    SpvTypeInfo ti{};
                    ti.opcode = op;
                    ti.count = insn[2];
                    ti.signedness = insn[3];
                    mod.types[insn[1]] = ti;
                }
                break;
            case kSpvOpTypeFloat:
                if (wc >= 3u) {
                    SpvTypeInfo ti{};
                    ti.opcode = op;
                    ti.count = insn[2];
                    mod.types[insn[1]] = ti;
                }
                break;
            case kSpvOpTypeVector:
            case kSpvOpTypeMatrix:
            case kSpvOpTypeArray:
                if (wc >= 4u) {
                    SpvTypeInfo ti{};
                    ti.opcode = op;
                    ti.sub_type = insn[2];
                    ti.count = insn[3];
                    mod.types[insn[1]] = ti;
                }
                break;
            case kSpvOpTypeRuntimeArray:
            case kSpvOpTypeSampledImage:
                if (wc >= 3u) {
                    SpvTypeInfo ti{};
                    ti.opcode = op;
                    ti.sub_type = insn[2];
                    mod.types[insn[1]] = ti;
                }
                break;
            case kSpvOpTypeImage:
                if (wc >= 9u) {
                    SpvTypeInfo ti{};
                    ti.opcode = op;
                    ti.sub_type = insn[2];
                    ti.image_dim = insn[3];
                    ti.image_arrayed = insn[5];
                    ti.image_sampled = insn[7];
                    ti.image_format = insn[8];
                    mod.types[insn[1]] = ti;
                }
                break;
            case kSpvOpTypeStruct:
                if (wc >= 2u) {
                    SpvTypeInfo ti{};
                    ti.opcode = op;
                    for (uint16_t m = 2u; m < wc; ++m) ti.members.push_back(insn[m]);
                    mod.types[insn[1]] = std::move(ti);
                }
                break;
            case kSpvOpTypePointer:
                if (wc >= 4u) {
                    SpvTypeInfo ti{};
                    ti.opcode = op;
                    ti.storage_class = insn[2];
                    ti.sub_type = insn[3];
                    mod.types[insn[1]] = ti;
                }
                break;
            case kSpvOpTypeFunction:
                if (wc >= 3u) {
                    SpvTypeInfo ti{};
                    ti.opcode = op;
                    ti.sub_type = insn[2];
                    for (uint16_t p = 3u; p < wc; ++p) ti.members.push_back(insn[p]);
                    mod.types[insn[1]] = std::move(ti);
                }
                break;
            case kSpvOpConstantTrue:
            case kSpvOpConstantFalse:
            case kSpvOpConstantNull:
            case kSpvOpUndef:
                if (wc >= 3u) {
                    SpvConstInfo ci{};
                    ci.opcode = op;
                    ci.type_id = insn[1];
                    ci.raw_u32 = (op == kSpvOpConstantTrue) ? 1u : 0u;
                    mod.constants[insn[2]] = std::move(ci);
                }
                break;
            case kSpvOpConstant:
                if (wc >= 4u) {
                    SpvConstInfo ci{};
                    ci.opcode = op;
                    ci.type_id = insn[1];
                    ci.raw_u32 = insn[3];
                    mod.constants[insn[2]] = std::move(ci);
                }
                break;
            case kSpvOpConstantComposite:
                if (wc >= 3u) {
                    SpvConstInfo ci{};
                    ci.opcode = op;
                    ci.type_id = insn[1];
                    for (uint16_t k = 3u; k < wc; ++k) ci.constituents.push_back(insn[k]);
                    mod.constants[insn[2]] = std::move(ci);
                }
                break;
            case kSpvOpVariable:
                if (wc >= 4u) {
                    SpvVarInfo gv{insn[2], insn[1], insn[3], (wc >= 5u ? insn[4] : 0u)};
                    mod.global_vars.push_back(gv);
                    mod.var_by_id[gv.result_id] = gv;
                }
                break;
            case kSpvOpFunction:
                if (wc < 5u) {
                    return std::unexpected(make_error(ErrorCode::ValidationError, "Malformed SPIR-V OpFunction"));
                }
                {
                    SpvFunction fn{};
                    fn.return_type_id = insn[1];
                    fn.result_id = insn[2];
                    fn.func_type_id = insn[4];
                    mod.func_index[fn.result_id] = mod.functions.size();
                    mod.functions.push_back(std::move(fn));
                    cur_func = &mod.functions.back();
                    cur_bb = nullptr;
                }
                break;
            default:
                break;
        }
    }

    if (cur_func != nullptr) {
        return std::unexpected(make_error(ErrorCode::ValidationError, "Unclosed SPIR-V OpFunction (missing OpFunctionEnd)"));
    }

    // Validate type graph acyclicity across ALL type opcodes (prevents stack overflow on cyclic ptr/array/struct types)
    {
        std::unordered_set<uint32_t> t_visited;
        std::unordered_set<uint32_t> t_visiting;
        bool type_cycle = false;
        auto check_type_acyclic = [&](auto&& self, uint32_t tid) -> void {
            if (type_cycle || t_visited.contains(tid)) return;
            auto it = mod.types.find(tid);
            if (it == mod.types.end()) return;
            if (!t_visiting.insert(tid).second) {
                type_cycle = true;
                return;
            }
            const SpvTypeInfo& ti = it->second;
            if (ti.sub_type != 0u) {
                self(self, ti.sub_type);
            }
            for (uint32_t m_tid : ti.members) {
                self(self, m_tid);
            }
            t_visiting.erase(tid);
            t_visited.insert(tid);
        };
        for (const auto& [tid, _] : mod.types) {
            check_type_acyclic(check_type_acyclic, tid);
            if (type_cycle) {
                return std::unexpected(make_error(ErrorCode::ValidationError, "Cyclic SPIR-V type definition detected"));
            }
        }
    }

    // Validate constant graph acyclicity (prevents stack overflow on cyclic OpConstantComposite)
    {
        std::unordered_set<uint32_t> c_visited;
        std::unordered_set<uint32_t> c_visiting;
        bool const_cycle = false;
        auto check_const_acyclic = [&](auto&& self, uint32_t cid) -> void {
            if (const_cycle || c_visited.contains(cid)) return;
            auto it = mod.constants.find(cid);
            if (it == mod.constants.end()) return;
            if (!c_visiting.insert(cid).second) {
                const_cycle = true;
                return;
            }
            for (uint32_t elem : it->second.constituents) {
                self(self, elem);
            }
            c_visiting.erase(cid);
            c_visited.insert(cid);
        };
        for (const auto& [cid, _] : mod.constants) {
            check_const_acyclic(check_const_acyclic, cid);
            if (const_cycle) {
                return std::unexpected(make_error(ErrorCode::ValidationError, "Cyclic SPIR-V OpConstantComposite detected"));
            }
        }
    }

    // Identify interface-block structs (UBO, SSBO, PushConstant, gl_PerVertex) vs value structs
    for (const SpvVarInfo& gv : mod.global_vars) {
        auto pit = mod.types.find(gv.ptr_type_id);
        if (pit == mod.types.end() || pit->second.opcode != kSpvOpTypePointer) continue;
        uint32_t pt = pit->second.sub_type;
        if (auto tit = mod.types.find(pt); tit != mod.types.end() &&
            (tit->second.opcode == kSpvOpTypeArray || tit->second.opcode == kSpvOpTypeRuntimeArray)) {
            pt = tit->second.sub_type;
        }
        if (gv.storage_class == kScUniform || gv.storage_class == kScStorageBuffer ||
            gv.storage_class == kScPushConstant || is_builtin_struct(mod, pt)) {
            if (auto tit = mod.types.find(pt); tit != mod.types.end() && tit->second.opcode == kSpvOpTypeStruct) {
                mod.interface_block_struct_ids.insert(pt);
            }
        }
    }

    // Assign unique sanitized struct & member names across all structs in deterministic ID order
    std::vector<uint32_t> all_struct_ids;
    for (const auto& [tid, ti] : mod.types) {
        if (ti.opcode == kSpvOpTypeStruct) all_struct_ids.push_back(tid);
    }
    std::sort(all_struct_ids.begin(), all_struct_ids.end());
    std::unordered_set<std::string> used_struct_names;
    for (uint32_t sid : all_struct_ids) {
        std::string raw = mod.names.contains(sid) ? mod.names[sid] : "";
        std::string base = sanitize_ident(raw, std::format("Struct_{}", sid));
        if (!used_struct_names.insert(base).second) {
            base = std::format("{}_{}", base, sid);
            used_struct_names.insert(base);
        }
        mod.struct_type_names[sid] = base;

        const auto& st = mod.types[sid];
        std::unordered_set<std::string> used_m;
        for (uint32_t mi = 0u; mi < static_cast<uint32_t>(st.members.size()); ++mi) {
            std::string mraw = mod.member_names.contains(member_key(sid, mi))
                ? mod.member_names[member_key(sid, mi)]
                : "";
            std::string mbase = sanitize_ident(mraw, std::format("m_{}", mi));
            if (!used_m.insert(mbase).second) {
                mbase = std::format("{}_{}", mbase, mi);
                used_m.insert(mbase);
            }
            mod.clean_member_names[member_key(sid, mi)] = mbase;
        }
    }

    // Topologically sort all non-interface-block value structs (inner before outer)
    std::unordered_set<uint32_t> visited_st;
    std::unordered_set<uint32_t> visiting_st;
    auto visit_type_for_structs = [&](auto&& self, uint32_t tid) -> void {
        if (visited_st.contains(tid) || visiting_st.contains(tid)) return;
        auto it = mod.types.find(tid);
        if (it == mod.types.end()) return;
        const SpvTypeInfo& ti = it->second;
        if (ti.opcode == kSpvOpTypeArray || ti.opcode == kSpvOpTypeRuntimeArray ||
            ti.opcode == kSpvOpTypePointer || ti.opcode == kSpvOpTypeVector ||
            ti.opcode == kSpvOpTypeMatrix) {
            visiting_st.insert(tid);
            self(self, ti.sub_type);
            visiting_st.erase(tid);
            visited_st.insert(tid);
            return;
        }
        if (ti.opcode != kSpvOpTypeStruct) return;
        if (is_builtin_struct(mod, tid)) return;
        visiting_st.insert(tid);
        for (uint32_t m_tid : ti.members) {
            self(self, m_tid);
        }
        visiting_st.erase(tid);
        visited_st.insert(tid);
        if (!mod.interface_block_struct_ids.contains(tid)) {
            mod.ordered_value_struct_ids.push_back(tid);
        }
    };
    for (uint32_t sid : all_struct_ids) {
        visit_type_for_structs(visit_type_for_structs, sid);
    }

    return mod;
}

SpirvReflection build_reflection(const SpvModule& mod) {
    SpirvReflection refl{};
    refl.spirv_version_major = mod.version_major;
    refl.spirv_version_minor = mod.version_minor;
    refl.generator_id = mod.generator_id;
    refl.id_bound = mod.id_bound;
    refl.stage = mod.stage;
    refl.entry_point = mod.entry_point;
    refl.local_size[0] = mod.local_size[0];
    refl.local_size[1] = mod.local_size[1];
    refl.local_size[2] = mod.local_size[2];
    refl.capabilities = mod.capabilities;

    std::unordered_map<std::string, uint32_t> struct_sizes;
    auto extract_struct_members = [&](uint32_t struct_id, uint32_t& out_total_bytes) {
        std::vector<SpirvStructMember> out;
        out_total_bytes = 0u;
        auto it = mod.types.find(struct_id);
        if (it == mod.types.end() || it->second.opcode != kSpvOpTypeStruct) return out;
        const auto& st = it->second;
        out.reserve(st.members.size());
        uint32_t running_off = 0u;
        for (uint32_t mi = 0u; mi < static_cast<uint32_t>(st.members.size()); ++mi) {
            SpirvStructMember sm{};
            auto mnit = mod.clean_member_names.find(member_key(struct_id, mi));
            sm.name = (mnit != mod.clean_member_names.end()) ? mnit->second : std::format("m_{}", mi);
            sm.type = resolve_type_desc(mod, st.members[mi]);
            sm.size_bytes = estimate_type_size_bytes(sm.type, &struct_sizes);
            auto moit = mod.member_offsets.find(member_key(struct_id, mi));
            sm.offset = (moit != mod.member_offsets.end()) ? moit->second : running_off;
            running_off = sm.offset + sm.size_bytes;
            out_total_bytes = std::max(out_total_bytes, running_off);
            out.push_back(std::move(sm));
        }
        return out;
    };

    for (uint32_t sid : mod.ordered_value_struct_ids) {
        SpirvStructDef sd{};
        sd.name = mod.struct_type_names.at(sid);
        sd.members = extract_struct_members(sid, sd.size_bytes);
        struct_sizes[sd.name] = sd.size_bytes;
        refl.struct_defs.push_back(std::move(sd));
    }

    for (const SpvVarInfo& v : mod.global_vars) {
        const SpvDecorations var_dec = mod.decorations.contains(v.result_id) ? mod.decorations.at(v.result_id) : SpvDecorations{};
        if (var_dec.is_builtin) continue;
        auto ptr_it = mod.types.find(v.ptr_type_id);
        if (ptr_it == mod.types.end() || ptr_it->second.opcode != kSpvOpTypePointer) continue;
        const uint32_t pointee_id = ptr_it->second.sub_type;
        if (is_builtin_struct(mod, pointee_id)) continue;

        const std::string var_name = mod.names.contains(v.result_id) ? mod.names.at(v.result_id) : "";
        const std::string type_name = mod.names.contains(pointee_id) ? mod.names.at(pointee_id) : "";

        if (v.storage_class == kScInput || v.storage_class == kScOutput) {
            if (!var_dec.has_location) continue;
            if (!mod.entry_interface_ids.empty() && !mod.entry_interface_ids.contains(v.result_id)) continue;
            SpirvStageIo io{};
            io.name = !var_name.empty()
                ? var_name
                : (v.storage_class == kScInput
                    ? std::format("in_loc_{}", var_dec.location)
                    : std::format("out_loc_{}", var_dec.location));
            io.location = var_dec.location;
            io.type = resolve_type_desc(mod, pointee_id);
            io.is_flat = var_dec.is_flat;
            if (v.storage_class == kScInput) refl.inputs.push_back(std::move(io));
            else refl.outputs.push_back(std::move(io));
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
            if (!var_dec.has_binding) continue;

            uint32_t base_type_id = pointee_id;
            uint32_t array_size = 1u;
            if (auto btit = mod.types.find(base_type_id); btit != mod.types.end()) {
                if (btit->second.opcode == kSpvOpTypeArray) {
                    array_size = std::max<uint32_t>(resolve_const_u32(mod, btit->second.count, 1u), 1u);
                    base_type_id = btit->second.sub_type;
                } else if (btit->second.opcode == kSpvOpTypeRuntimeArray) {
                    array_size = 0u;
                    base_type_id = btit->second.sub_type;
                }
            }

            const SpvDecorations base_dec = mod.decorations.contains(base_type_id) ? mod.decorations.at(base_type_id) : SpvDecorations{};
            auto btit = mod.types.find(base_type_id);
            if (btit == mod.types.end()) continue;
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
                const SpirvTypeDesc sd = resolve_type_desc(mod, sampled_type_id);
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
                if (auto iit = mod.types.find(bt.sub_type); iit != mod.types.end() && iit->second.opcode == kSpvOpTypeImage) {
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

// ============================================================================
// Reflection-Only Stub Emitters (Used when no OpFunction body exists or via transpile_from_reflection)
// ============================================================================
std::string emit_glsl460_stub(const SpirvReflection& refl,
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

    emit_struct_defs(ss, ShaderTargetLanguage::Glsl460, refl.struct_defs);

    std::unordered_set<std::string> used_names;
    for (const auto& sd : refl.struct_defs) used_names.insert(sd.name);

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

    std::vector<std::string> out_var_names;
    out_var_names.reserve(refl.outputs.size());
    for (size_t oi = 0u; oi < refl.outputs.size(); ++oi) {
        const SpirvStageIo& io = refl.outputs[oi];
        std::string raw_out = sanitize_ident(io.name, std::format("out_loc{}", io.location));
        if (used_names.contains(raw_out)) raw_out = "out_" + raw_out;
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

    uint32_t next_ubo_slot = 0u;
    if (refl.push_constants.has_value()) {
        const auto& pc = *refl.push_constants;
        const std::string pc_name = make_unique_ident(sanitize_ident(pc.name, "pc"), 15u, 0u, 0u, used_names);
        ss << "layout(std140, binding = " << opts.gl_push_constant_slot << ") uniform PushConstantsBlock {\n";
        if (pc.members.empty()) {
            ss << "    vec4 data[4];\n";
        } else {
            for (size_t i = 0u; i < pc.members.size(); ++i) {
                const auto& m = pc.members[i];
                const std::string mn = sanitize_ident(m.name, std::format("m{}", i));
                ss << "    " << format_glsl_type(m.type) << " " << mn;
                if (m.type.array_size > 1u) ss << "[" << m.type.array_size << "]";
                ss << ";\n";
            }
        }
        ss << "} " << pc_name << ";\n\n";
    }

    uint32_t scalar_sampler_count = 0u, array_sampler_count = 0u;
    uint32_t scalar_img_count = 0u, array_img_count = 0u;
    for (const auto& b : refl.bindings) {
        if (b.kind == SpirvResourceKind::CombinedImageSampler || b.kind == SpirvResourceKind::SampledImage) {
            if (b.array_size == 1u) ++scalar_sampler_count; else ++array_sampler_count;
        } else if (b.kind == SpirvResourceKind::StorageImage) {
            if (b.array_size == 1u) ++scalar_img_count; else ++array_img_count;
        }
    }
    const uint32_t max_sampler_array_len = (array_sampler_count > 0u)
        ? std::max<uint32_t>(1u, (16u > scalar_sampler_count ? (16u - scalar_sampler_count) : 1u) / array_sampler_count)
        : 1u;
    const uint32_t max_img_array_len = (array_img_count > 0u)
        ? std::max<uint32_t>(1u, (8u > scalar_img_count ? (8u - scalar_img_count) : 1u) / array_img_count)
        : 1u;

    uint32_t next_ssbo_slot = 0u, next_tex_unit = 0u, next_img_unit = 0u;
    for (size_t bi = 0u; bi < refl.bindings.size(); ++bi) {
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
            if (refl.push_constants.has_value() && next_ubo_slot == opts.gl_push_constant_slot) ++next_ubo_slot;
            const uint32_t ubo_slot = next_ubo_slot++;
            slot.target_index = ubo_slot;
            slot.hlsl_register_kind = 'b';
            ss << "layout(std140, binding = " << ubo_slot << ") uniform " << btype << " {\n";
            if (b.members.empty()) {
                ss << "    vec4 raw_data[4];\n";
            } else {
                std::unordered_set<std::string> m_used;
                for (size_t i = 0u; i < b.members.size(); ++i) {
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
                for (size_t i = 0u; i < b.members.size(); ++i) {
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
                : std::min<uint32_t>(b.array_size == 0u ? max_sampler_array_len : b.array_size, max_sampler_array_len);
            const uint32_t unit = next_tex_unit;
            next_tex_unit += array_len;
            slot.target_index = unit;
            slot.hlsl_register_kind = 't';
            ss << "layout(binding = " << unit << ") uniform " << samp_type << " " << bname;
            if (b.array_size != 1u) ss << "[" << array_len << "]";
            ss << ";\n";
        } else if (b.kind == SpirvResourceKind::StorageImage) {
            const GlslImageFormatMeta fmeta = resolve_spv_image_format(b.image_format, b.image_scalar);
            const std::string img_type = glsl_storage_image_type(b, fmeta.scalar_kind);
            const uint32_t array_len = (b.array_size == 1u)
                ? 1u
                : std::min<uint32_t>(b.array_size == 0u ? max_img_array_len : b.array_size, max_img_array_len);
            const uint32_t unit = next_img_unit;
            next_img_unit += array_len;
            slot.target_index = unit;
            slot.hlsl_register_kind = 'u';
            ss << "layout(binding = " << unit;
            if (fmeta.qualifier[0] != '\0') ss << ", " << fmeta.qualifier;
            else if (!b.readonly) {
                if (fmeta.scalar_kind == SpirvScalarKind::UInt) ss << ", rgba32ui";
                else if (fmeta.scalar_kind == SpirvScalarKind::Int) ss << ", rgba32i";
                else ss << ", rgba16f";
            }
            ss << ") " << (b.readonly ? "readonly " : (b.writeonly ? "writeonly " : ""))
               << "uniform " << img_type << " " << bname;
            if (b.array_size != 1u) ss << "[" << array_len << "]";
            ss << ";\n";
        } else {
            ss << "// Unmapped resource: " << bname << " (" << to_string(b.kind) << ")\n";
        }
        out_map.push_back(slot);
    }

    if (opts.emit_entry_stub) {
        ss << "\nvoid main() {\n";
        if (refl.stage == ShaderStage::Vertex) ss << "    gl_Position = vec4(0.0, 0.0, 0.0, 1.0);\n";
        for (size_t i = 0u; i < refl.outputs.size(); ++i) {
            ss << "    " << out_var_names[i] << " = " << format_zero_value(ShaderTargetLanguage::Glsl460, refl.outputs[i].type) << ";\n";
        }
        ss << "}\n";
    }
    return ss.str();
}

std::string emit_hlsl_sm6_stub(const SpirvReflection& refl,
                               const ShaderCrossOptions& opts,
                               std::vector<TargetBindingSlot>& out_map) {
    std::ostringstream ss;
    ss << "// Cross-compiled HLSL SM 6.0 (Direct3D 12) from SPIR-V "
       << refl.spirv_version_major << "." << refl.spirv_version_minor
       << " (" << to_string(refl.stage) << ")\n\n";

    emit_struct_defs(ss, ShaderTargetLanguage::HlslSm6, refl.struct_defs);

    uint32_t next_b = 0u, next_t = 0u, next_u = 0u, next_s = 0u;
    if (refl.push_constants.has_value()) {
        const auto& pc = *refl.push_constants;
        ss << "cbuffer PushConstants : register(b0, space15) {\n";
        if (pc.members.empty()) ss << "    float4 pc_data[4];\n";
        else {
            for (size_t i = 0u; i < pc.members.size(); ++i) {
                const auto& m = pc.members[i];
                ss << "    " << format_hlsl_type(m.type) << " pc_" << sanitize_ident(m.name, std::format("m{}", i));
                if (m.type.array_size > 1u) ss << "[" << m.type.array_size << "]";
                ss << ";\n";
            }
        }
        ss << "};\n\n";
    }

    std::unordered_set<std::string> hlsl_used;
    for (size_t bi = 0u; bi < refl.bindings.size(); ++bi) {
        const auto& b = refl.bindings[bi];
        const std::string bname = make_unique_ident(
            sanitize_ident(b.name, std::format("set{}_binding{}", b.set, b.binding)),
            b.set, b.binding, bi, hlsl_used);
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
            if (b.members.empty()) ss << "    float4 " << bname << "_data[4];\n";
            else {
                for (size_t i = 0u; i < b.members.size(); ++i) {
                    const auto& m = b.members[i];
                    ss << "    " << format_hlsl_type(m.type) << " " << bname << "_"
                       << sanitize_ident(m.name, std::format("field_{}", i));
                    if (m.type.array_size > 1u) ss << "[" << m.type.array_size << "]";
                    ss << ";\n";
                }
            }
            ss << "};\n\n";
        } else if (b.kind == SpirvResourceKind::StorageBuffer) {
            std::string elem_t = "float4";
            if (b.members.size() == 1u) {
                elem_t = format_hlsl_type(b.members[0].type);
            } else if (!b.members.empty()) {
                elem_t = std::format("HlslBlk_{}", bi);
                ss << "struct " << elem_t << " {\n";
                for (size_t i = 0u; i < b.members.size(); ++i) {
                    const auto& m = b.members[i];
                    ss << "    " << format_hlsl_type(m.type) << " " << sanitize_ident(m.name, std::format("m{}", i));
                    if (m.type.array_size > 1u) ss << "[" << m.type.array_size << "]";
                    ss << ";\n";
                }
                ss << "};\n";
            }
            if (b.readonly) {
                const uint32_t reg = next_t++;
                slot.target_index = reg;
                slot.hlsl_register_kind = 't';
                ss << "StructuredBuffer<" << elem_t << "> " << bname << " : register(t" << reg << ", space" << b.set << ");\n";
            } else {
                const uint32_t reg = next_u++;
                slot.target_index = reg;
                slot.hlsl_register_kind = 'u';
                ss << "RWStructuredBuffer<" << elem_t << "> " << bname << " : register(u" << reg << ", space" << b.set << ");\n";
            }
        } else if (b.kind == SpirvResourceKind::CombinedImageSampler || b.kind == SpirvResourceKind::SampledImage) {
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
                ss << "SamplerState " << bname << "_sampler";
                if (b.array_size == 0u) ss << "[]";
                else if (b.array_size > 1u) ss << "[" << b.array_size << "]";
                ss << " : register(s" << sreg << ", space" << b.set << ");\n";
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
            ss << "RaytracingAccelerationStructure " << bname << " : register(t" << treg << ", space" << b.set << ");\n";
        }
        out_map.push_back(slot);
    }

    if (opts.emit_entry_stub) {
        const std::string ep = sanitize_ident(refl.entry_point, "main");
        ss << "\n";
        if (refl.stage == ShaderStage::Vertex) {
            ss << "struct VSInput {\n";
            if (refl.inputs.empty()) ss << "    uint vertex_id : SV_VertexID;\n";
            else {
                for (const auto& io : refl.inputs) {
                    ss << "    " << format_hlsl_type(io.type) << " " << sanitize_ident(io.name, std::format("in{}", io.location))
                       << " : TEXCOORD" << io.location << ";\n";
                }
            }
            ss << "};\nstruct VSOutput {\n    float4 position : SV_Position;\n";
            for (const auto& io : refl.outputs) {
                ss << "    " << (io.is_flat ? "nointerpolation " : "")
                   << format_hlsl_type(io.type) << " " << sanitize_ident(io.name, std::format("out{}", io.location))
                   << " : TEXCOORD" << io.location << ";\n";
            }
            ss << "};\nVSOutput " << ep << "(VSInput input) {\n    VSOutput o = (VSOutput)0;\n    o.position = float4(0.0, 0.0, 0.0, 1.0);\n    return o;\n}\n";
        } else if (refl.stage == ShaderStage::Fragment) {
            ss << "struct PSInput {\n    float4 position : SV_Position;\n";
            for (const auto& io : refl.inputs) {
                ss << "    " << (io.is_flat ? "nointerpolation " : "")
                   << format_hlsl_type(io.type) << " " << sanitize_ident(io.name, std::format("in{}", io.location))
                   << " : TEXCOORD" << io.location << ";\n";
            }
            ss << "};\nfloat4 " << ep << "(PSInput input) : SV_Target0 {\n    return float4(0.0, 0.0, 0.0, 1.0);\n}\n";
        } else if (refl.stage == ShaderStage::Compute) {
            ss << "[numthreads(" << refl.local_size[0] << ", " << refl.local_size[1] << ", " << refl.local_size[2] << ")]\n"
               << "void " << ep << "(uint3 tid : SV_DispatchThreadID) {\n}\n";
        } else {
            ss << "void " << ep << "() {}\n";
        }
    }
    return ss.str();
}

std::string emit_msl23_stub(const SpirvReflection& refl,
                            const ShaderCrossOptions& opts,
                            std::vector<TargetBindingSlot>& out_map) {
    std::ostringstream ss;
    ss << "#include <metal_stdlib>\nusing namespace metal;\n\n";
    ss << "// Cross-compiled MSL 2.3 (Apple Metal) from SPIR-V "
       << refl.spirv_version_major << "." << refl.spirv_version_minor
       << " (" << to_string(refl.stage) << ")\n\n";

    emit_struct_defs(ss, ShaderTargetLanguage::Msl23, refl.struct_defs);

    uint32_t next_buf = (refl.stage == ShaderStage::Vertex) ? (opts.msl_vertex_buffer_base + 1u) : 0u;
    uint32_t next_tex = 0u, next_samp = 0u;

    if (refl.push_constants.has_value()) {
        const auto& pc = *refl.push_constants;
        ss << "struct PushConstants {\n";
        if (pc.members.empty()) ss << "    float4 data[4];\n";
        else {
            for (size_t i = 0u; i < pc.members.size(); ++i) {
                const auto& m = pc.members[i];
                ss << "    " << format_msl_type(m.type) << " " << sanitize_ident(m.name, std::format("m{}", i));
                if (m.type.array_size > 1u) ss << "[" << m.type.array_size << "]";
                ss << ";\n";
            }
        }
        ss << "};\n\n";
    }

    std::vector<std::string> param_decls;
    std::unordered_set<std::string> msl_used;
    if (refl.push_constants.has_value()) {
        msl_used.insert("pc");
        param_decls.push_back(std::format("constant PushConstants& pc [[buffer({})]]", next_buf++));
    }

    for (size_t bi = 0u; bi < refl.bindings.size(); ++bi) {
        const auto& b = refl.bindings[bi];
        const std::string bname = make_unique_ident(
            sanitize_ident(b.name, std::format("set{}_binding{}", b.set, b.binding)),
            b.set, b.binding, bi, msl_used);
        const std::string sname = std::format("MtlBlock_{}", bi);
        TargetBindingSlot slot{};
        slot.name = bname;
        slot.vk_set = b.set;
        slot.vk_binding = b.binding;
        slot.kind = b.kind;

        if (b.kind == SpirvResourceKind::UniformBuffer || b.kind == SpirvResourceKind::StorageBuffer) {
            ss << "struct " << sname << " {\n";
            if (b.members.empty()) ss << "    float4 data[4];\n";
            else {
                for (size_t i = 0u; i < b.members.size(); ++i) {
                    const auto& m = b.members[i];
                    ss << "    " << format_msl_type(m.type) << " " << sanitize_ident(m.name, std::format("field_{}", i));
                    if (m.type.array_size > 1u) ss << "[" << m.type.array_size << "]";
                    else if (m.type.array_size == 0u) ss << "[1]";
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
            param_decls.push_back(std::format("{}<{}, {}> {} [[texture({})]]", tkind, msl_texel_scalar(b.image_scalar), access, bname, tidx));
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
                ss << "    " << format_msl_type(io.type) << " " << sanitize_ident(io.name, std::format("in{}", io.location))
                   << " [[attribute(" << io.location << ")]];\n";
            }
            ss << "};\nstruct VertexOut {\n    float4 position [[position]];\n";
            for (const auto& io : refl.outputs) {
                ss << "    " << format_msl_type(io.type) << " " << sanitize_ident(io.name, std::format("out{}", io.location))
                   << " [[user(locn" << io.location << ")]]" << (io.is_flat ? " [[flat]]" : "") << ";\n";
            }
            ss << "};\nvertex VertexOut " << ep << "(VertexIn in_v [[stage_in]]";
            for (const auto& p : param_decls) ss << ",\n    " << p;
            ss << ") {\n    VertexOut o{};\n    o.position = float4(0.0, 0.0, 0.0, 1.0);\n    return o;\n}\n";
        } else if (refl.stage == ShaderStage::Fragment) {
            ss << "struct FragmentIn {\n";
            for (const auto& io : refl.inputs) {
                ss << "    " << format_msl_type(io.type) << " " << sanitize_ident(io.name, std::format("in{}", io.location))
                   << " [[user(locn" << io.location << ")]]" << (io.is_flat ? " [[flat]]" : "") << ";\n";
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

std::string emit_wgsl_stub(const SpirvReflection& refl,
                           const ShaderCrossOptions& opts,
                           std::vector<TargetBindingSlot>& out_map) {
    std::ostringstream ss;
    ss << "// Cross-compiled WGSL (WebGPU) from SPIR-V "
       << refl.spirv_version_major << "." << refl.spirv_version_minor
       << " (" << to_string(refl.stage) << ")\n\n";

    emit_struct_defs(ss, ShaderTargetLanguage::Wgsl, refl.struct_defs);

    uint32_t next_extra_binding = 64u;
    if (refl.push_constants.has_value()) {
        const auto& pc = *refl.push_constants;
        ss << "struct PushConstants {\n";
        if (pc.members.empty()) ss << "    data: array<vec4<f32>, 4>,\n";
        else {
            for (size_t i = 0u; i < pc.members.size(); ++i) {
                const auto& m = pc.members[i];
                const std::string mn = sanitize_ident(m.name, std::format("m{}", i));
                if (m.type.array_size > 1u) ss << "    " << mn << ": array<" << format_wgsl_type(m.type) << ", " << m.type.array_size << ">,\n";
                else ss << "    " << mn << ": " << format_wgsl_type(m.type) << ",\n";
            }
        }
        ss << "};\n@group(3) @binding(0) var<uniform> pc: PushConstants;\n\n";
    }

    std::unordered_set<std::string> wgsl_used;
    if (refl.push_constants.has_value()) wgsl_used.insert("pc");
    for (size_t bi = 0u; bi < refl.bindings.size(); ++bi) {
        const auto& b = refl.bindings[bi];
        const std::string bname = make_unique_ident(
            sanitize_ident(b.name, std::format("set{}_binding{}", b.set, b.binding)),
            b.set, b.binding, bi, wgsl_used);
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
            if (b.members.empty()) ss << "    data: array<vec4<f32>, 4>,\n";
            else {
                for (size_t i = 0u; i < b.members.size(); ++i) {
                    const auto& m = b.members[i];
                    const std::string mn = sanitize_ident(m.name, std::format("field_{}", i));
                    if (m.type.array_size == 0u) ss << "    " << mn << ": array<" << format_wgsl_type(m.type) << ">,\n";
                    else if (m.type.array_size > 1u) ss << "    " << mn << ": array<" << format_wgsl_type(m.type) << ", " << m.type.array_size << ">,\n";
                    else ss << "    " << mn << ": " << format_wgsl_type(m.type) << ",\n";
                }
            }
            ss << "};\n";
            if (b.kind == SpirvResourceKind::UniformBuffer) {
                ss << "@group(" << b.set << ") @binding(" << b.binding << ") var<uniform> " << bname << ": " << sname << ";\n\n";
            } else {
                ss << "@group(" << b.set << ") @binding(" << b.binding << ") var<storage, "
                   << (b.readonly ? "read" : "read_write") << "> " << bname << ": " << sname << ";\n\n";
            }
        } else if (b.kind == SpirvResourceKind::CombinedImageSampler || b.kind == SpirvResourceKind::SampledImage) {
            const char* tk = "texture_2d<f32>";
            if (b.image_dim == SpirvImageDim::Dim3D) tk = "texture_3d<f32>";
            else if (b.image_dim == SpirvImageDim::Cube) tk = "texture_cube<f32>";
            else if (b.image_arrayed) tk = "texture_2d_array<f32>";
            ss << "@group(" << b.set << ") @binding(" << b.binding << ") var " << bname << ": " << tk << ";\n";
            if (b.kind == SpirvResourceKind::CombinedImageSampler) {
                ss << "@group(" << b.set << ") @binding(" << next_extra_binding++ << ") var " << bname << "_sampler: sampler;\n";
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
                ss << "    @location(" << io.location << ") " << (io.is_flat ? "@interpolate(flat) " : "")
                   << sanitize_ident(io.name, std::format("out{}", io.location)) << ": " << format_wgsl_type(io.type) << ",\n";
            }
            ss << "};\n@vertex fn " << ep << "() -> VertexOut {\n    var o: VertexOut;\n    o.position = vec4<f32>(0.0, 0.0, 0.0, 1.0);\n    return o;\n}\n";
        } else if (refl.stage == ShaderStage::Fragment) {
            ss << "@fragment fn " << ep << "() -> @location(0) vec4<f32> {\n    return vec4<f32>(0.0, 0.0, 0.0, 1.0);\n}\n";
        } else if (refl.stage == ShaderStage::Compute) {
            ss << "@compute @workgroup_size(" << refl.local_size[0] << ", " << refl.local_size[1] << ", " << refl.local_size[2] << ")\n"
               << "fn " << ep << "(@builtin(global_invocation_id) gid: vec3<u32>) {\n}\n";
        } else {
            ss << "@compute @workgroup_size(1, 1, 1) fn " << ep << "() {}\n";
        }
    }
    return ss.str();
}

// ============================================================================
// REAL Structured SPIR-V SSA/CFG Function-Body Decompiler (All 4 Targets!)
// ============================================================================
class SpirvBodyDecompiler {
public:
    SpirvBodyDecompiler(const SpvModule& mod,
                        const SpirvReflection& refl,
                        const ShaderCrossOptions& opts,
                        std::vector<TargetBindingSlot>& out_map)
        : mod_(mod), refl_(refl), opts_(opts), lang_(opts.target), out_map_(out_map) {}

    [[nodiscard]] Result<std::string> run(uint32_t& out_translated_insns) {
        const SpvFunction* entry = find_entry_function();
        if (!entry || entry->blocks.empty()) {
            return std::unexpected(make_error(ErrorCode::ValidationError, "No entry function blocks to decompile"));
        }

        // 1. Register globals, stage IOs, builtins, and resources -> target names & layouts
        setup_global_mappings();

        // 2. Analyze SSA types, cross-block variables, and OpPhi edges in entry function
        analyze_function(*entry);

        // 3. Emit entry function body into a buffer first so we know which helper functions
        //    and built-in entry inputs are referenced!
        std::ostringstream body_ss;
        emit_function_body(*entry, body_ss);
        if (!cfg_error_.empty()) {
            return std::unexpected(make_error(ErrorCode::ValidationError, cfg_error_));
        }

        // 4. Assemble complete shader source: header, helpers, structs, resources, IOs, entry point
        std::ostringstream out;
        emit_module_header_and_decls(out, *entry);
        out << body_ss.str();
        emit_entry_epilogue(out);

        out_translated_insns = translated_insn_count_;
        return out.str();
    }

private:
    enum class VarKind : uint8_t {
        Local = 0,
        StageInput,
        StageOutput,
        BuiltIn,
        BuiltInStruct, // gl_PerVertex
        PushConstant,
        UniformBuffer,
        StorageBuffer,
        CombinedSampler,
        SampledImage,
        StorageImage,
        Sampler,
        PrivateGlobal,
        WorkgroupGlobal
    };

    struct VarMeta {
        uint32_t var_id = 0u;
        uint32_t pointee_type_id = 0u;
        VarKind kind = VarKind::Local;
        std::string name;         // Target identifier (e.g. "ubo", "in_pos", "_in.in_pos")
        std::string sampler_name; // For HLSL/MSL/WGSL combined image sampler
        uint32_t location = 0u;
        uint32_t builtin = UINT32_MAX;
        uint32_t set = 0u;
        uint32_t binding = 0u;
        bool is_flat = false;
        bool readonly = false;
        bool writeonly = false;
        uint32_t array_cap = 0u;         // Non-zero when GLSL capped sampler/image array length
        uint32_t hlsl_ssbo_mode = 0u;    // 0=normal struct, 1=single runtime-array StructuredBuffer<T>, 2=fixed struct StructuredBuffer<T>[0]
        SpirvImageDim image_dim = SpirvImageDim::Dim2D;
        bool image_arrayed = false;
        uint32_t image_format = 0u;
        SpirvScalarKind image_scalar = SpirvScalarKind::Float;
    };

    struct ExprVal {
        std::string code;
        uint32_t type_id = 0u;
        bool is_pointer = false;
        uint32_t ptr_base_var_id = 0u; // Original global/local var for image/sampler resolution
        std::string sampler_expr;      // Accompanying sampler expression for HLSL/MSL/WGSL combined sampler arrays
        bool is_hlsl_mat_col_ptr = false;
        std::string hlsl_mat_expr;
        std::string hlsl_mat_col_idx;
        bool is_wgsl_atomic_ptr = false;
    };

    struct PhiCopy {
        uint32_t phi_id = 0u;
        uint32_t val_id = 0u;
        uint32_t type_id = 0u;
    };

    const SpvFunction* find_entry_function() const noexcept {
        if (auto it = mod_.func_index.find(mod_.entry_func_id); it != mod_.func_index.end()) {
            return &mod_.functions[it->second];
        }
        return mod_.functions.empty() ? nullptr : &mod_.functions[0];
    }

    uint32_t pointee_of_ptr(uint32_t ptr_type_id) const noexcept {
        auto it = mod_.types.find(ptr_type_id);
        if (it != mod_.types.end() && it->second.opcode == kSpvOpTypePointer) {
            return it->second.sub_type;
        }
        return ptr_type_id;
    }

    std::string type_name_for(uint32_t type_id) const {
        return format_target_type(lang_, resolve_type_desc(mod_, type_id));
    }

    bool is_opaque_resource_type(uint32_t type_id) const noexcept {
        auto it = mod_.types.find(type_id);
        if (it == mod_.types.end()) return false;
        const uint16_t op = it->second.opcode;
        return op == kSpvOpTypeImage || op == kSpvOpTypeSampler ||
               op == kSpvOpTypeSampledImage || op == kSpvOpTypeAccelerationStructureKHR;
    }

    void setup_global_mappings() {
        used_names_.clear();
        for (const auto& sd : refl_.struct_defs) used_names_.insert(sd.name);

        // Precompute GLSL sampler & storage-image array limits so we stay inside GL 4.6 Core limits
        uint32_t scalar_samp = 0u, array_samp = 0u, scalar_img = 0u, array_img = 0u;
        for (const auto& b : refl_.bindings) {
            if (b.kind == SpirvResourceKind::CombinedImageSampler || b.kind == SpirvResourceKind::SampledImage) {
                if (b.array_size == 1u) ++scalar_samp; else ++array_samp;
            } else if (b.kind == SpirvResourceKind::StorageImage) {
                if (b.array_size == 1u) ++scalar_img; else ++array_img;
            }
        }
        gl_max_sampler_arr_ = (array_samp > 0u)
            ? std::max<uint32_t>(1u, (16u > scalar_samp ? (16u - scalar_samp) : 1u) / array_samp)
            : 1u;
        gl_max_img_arr_ = (array_img > 0u)
            ? std::max<uint32_t>(1u, (8u > scalar_img ? (8u - scalar_img) : 1u) / array_img)
            : 1u;

        // Sort global resource/IO variables deterministically matching SpirvReflection order
        std::vector<const SpvVarInfo*> sorted_inputs, sorted_outputs, sorted_bindings;
        for (const SpvVarInfo& v : mod_.global_vars) {
            const uint32_t pt = pointee_of_ptr(v.ptr_type_id);
            const SpvDecorations vdec = mod_.decorations.contains(v.result_id) ? mod_.decorations.at(v.result_id) : SpvDecorations{};
            if (vdec.is_builtin) {
                VarMeta m{};
                m.var_id = v.result_id;
                m.pointee_type_id = pt;
                m.kind = VarKind::BuiltIn;
                m.builtin = vdec.builtin;
                m.name = builtin_var_expr(vdec.builtin, pt);
                vars_[v.result_id] = m;
                used_builtins_.insert(vdec.builtin);
                continue;
            }
            if (is_builtin_struct(mod_, pt)) {
                VarMeta m{};
                m.var_id = v.result_id;
                m.pointee_type_id = pt;
                m.kind = VarKind::BuiltInStruct;
                m.name = "gl_PerVertex";
                vars_[v.result_id] = m;
                continue;
            }
            if (v.storage_class == kScInput && vdec.has_location) {
                if (mod_.entry_interface_ids.empty() || mod_.entry_interface_ids.contains(v.result_id)) {
                    sorted_inputs.push_back(&v);
                }
            } else if (v.storage_class == kScOutput && vdec.has_location) {
                if (mod_.entry_interface_ids.empty() || mod_.entry_interface_ids.contains(v.result_id)) {
                    sorted_outputs.push_back(&v);
                }
            } else if (v.storage_class == kScPushConstant) {
                const std::string raw = mod_.names.contains(v.result_id) ? mod_.names.at(v.result_id) : "pc";
                VarMeta m{};
                m.var_id = v.result_id;
                m.pointee_type_id = pt;
                m.kind = VarKind::PushConstant;
                m.name = make_unique_ident(sanitize_ident(raw, "pc"), 15u, 0u, 0u, used_names_);
                vars_[v.result_id] = m;
                push_const_var_id_ = v.result_id;
            } else if ((v.storage_class == kScUniform || v.storage_class == kScStorageBuffer ||
                        v.storage_class == kScUniformConstant) && vdec.has_binding) {
                sorted_bindings.push_back(&v);
            } else if (v.storage_class == kScPrivate || v.storage_class == kScWorkgroup) {
                const std::string raw = mod_.names.contains(v.result_id) ? mod_.names.at(v.result_id) : std::format("g_{}", v.result_id);
                VarMeta m{};
                m.var_id = v.result_id;
                m.pointee_type_id = pt;
                m.kind = (v.storage_class == kScWorkgroup) ? VarKind::WorkgroupGlobal : VarKind::PrivateGlobal;
                m.name = make_unique_ident(sanitize_ident(raw, std::format("g_{}", v.result_id)), 0u, 0u, v.result_id, used_names_);
                vars_[v.result_id] = m;
                extra_global_var_ids_.push_back(v.result_id);
            }
        }

        auto loc_cmp = [&](const SpvVarInfo* a, const SpvVarInfo* b) {
            return mod_.decorations.at(a->result_id).location < mod_.decorations.at(b->result_id).location;
        };
        std::sort(sorted_inputs.begin(), sorted_inputs.end(), loc_cmp);
        std::sort(sorted_outputs.begin(), sorted_outputs.end(), loc_cmp);

        auto bind_cmp = [&](const SpvVarInfo* a, const SpvVarInfo* b) {
            const auto& da = mod_.decorations.at(a->result_id);
            const auto& db = mod_.decorations.at(b->result_id);
            const uint32_t sa = da.has_set ? da.set : 0u;
            const uint32_t sb = db.has_set ? db.set : 0u;
            if (sa != sb) return sa < sb;
            return da.binding < db.binding;
        };
        std::sort(sorted_bindings.begin(), sorted_bindings.end(), bind_cmp);

        for (size_t i = 0u; i < sorted_inputs.size(); ++i) {
            const SpvVarInfo* v = sorted_inputs[i];
            const auto& dec = mod_.decorations.at(v->result_id);
            const uint32_t pt = pointee_of_ptr(v->ptr_type_id);
            const std::string raw = mod_.names.contains(v->result_id) ? mod_.names.at(v->result_id) : "";
            const std::string nm = make_unique_ident(
                sanitize_ident(raw, std::format("in_loc{}", dec.location)), 0u, dec.location, i, used_names_);
            VarMeta m{};
            m.var_id = v->result_id;
            m.pointee_type_id = pt;
            m.kind = VarKind::StageInput;
            m.name = nm;
            m.location = dec.location;
            m.is_flat = dec.is_flat;
            vars_[v->result_id] = m;
            input_var_ids_.push_back(v->result_id);
        }

        for (size_t i = 0u; i < sorted_outputs.size(); ++i) {
            const SpvVarInfo* v = sorted_outputs[i];
            const auto& dec = mod_.decorations.at(v->result_id);
            const uint32_t pt = pointee_of_ptr(v->ptr_type_id);
            const std::string raw = mod_.names.contains(v->result_id) ? mod_.names.at(v->result_id) : "";
            std::string cand = sanitize_ident(raw, std::format("out_loc{}", dec.location));
            if (used_names_.contains(cand)) cand = "out_" + cand;
            const std::string nm = make_unique_ident(std::move(cand), 0u, dec.location, i, used_names_);
            VarMeta m{};
            m.var_id = v->result_id;
            m.pointee_type_id = pt;
            m.kind = VarKind::StageOutput;
            m.name = nm;
            m.location = dec.location;
            m.is_flat = dec.is_flat;
            vars_[v->result_id] = m;
            output_var_ids_.push_back(v->result_id);
        }

        for (size_t bi = 0u; bi < sorted_bindings.size(); ++bi) {
            const SpvVarInfo* v = sorted_bindings[bi];
            const auto& vdec = mod_.decorations.at(v->result_id);
            const uint32_t pt = pointee_of_ptr(v->ptr_type_id);
            uint32_t base_tid = pt;
            uint32_t arr_sz = 1u;
            if (auto it = mod_.types.find(base_tid); it != mod_.types.end()) {
                if (it->second.opcode == kSpvOpTypeArray) {
                    arr_sz = std::max<uint32_t>(resolve_const_u32(mod_, it->second.count, 1u), 1u);
                    base_tid = it->second.sub_type;
                } else if (it->second.opcode == kSpvOpTypeRuntimeArray) {
                    arr_sz = 0u;
                    base_tid = it->second.sub_type;
                }
            }
            const auto btit = mod_.types.find(base_tid);
            if (btit == mod_.types.end()) continue;
            const SpvTypeInfo& bt = btit->second;
            const SpvDecorations bdec = mod_.decorations.contains(base_tid) ? mod_.decorations.at(base_tid) : SpvDecorations{};

            const uint32_t set_idx = vdec.has_set ? vdec.set : 0u;
            const uint32_t bind_idx = vdec.binding;
            const std::string vraw = mod_.names.contains(v->result_id) ? mod_.names.at(v->result_id) : "";
            const std::string traw = mod_.names.contains(base_tid) ? mod_.names.at(base_tid) : "";
            const std::string nm = make_unique_ident(
                sanitize_ident(!vraw.empty() ? vraw : traw, std::format("set{}_binding{}", set_idx, bind_idx)),
                set_idx, bind_idx, bi, used_names_);

            VarMeta m{};
            m.var_id = v->result_id;
            m.pointee_type_id = pt;
            m.name = nm;
            m.set = set_idx;
            m.binding = bind_idx;
            m.readonly = vdec.is_non_writable || bdec.is_non_writable;
            m.writeonly = vdec.is_non_readable || bdec.is_non_readable;

            auto resolve_img_sc = [&](uint32_t stid) noexcept {
                const SpirvTypeDesc sd = resolve_type_desc(mod_, stid);
                return (sd.scalar == SpirvScalarKind::Int || sd.scalar == SpirvScalarKind::UInt) ? sd.scalar : SpirvScalarKind::Float;
            };

            if (v->storage_class == kScStorageBuffer || (v->storage_class == kScUniform && bdec.is_buffer_block)) {
                m.kind = VarKind::StorageBuffer;
                if (bt.opcode == kSpvOpTypeStruct && bt.members.size() == 1u) {
                    auto mit = mod_.types.find(bt.members[0]);
                    if (mit != mod_.types.end() && mit->second.opcode == kSpvOpTypeRuntimeArray) {
                        m.hlsl_ssbo_mode = 1u; // StructuredBuffer<ElemT>
                    } else {
                        m.hlsl_ssbo_mode = 2u; // StructuredBuffer<BlockT> indexed at [0]
                    }
                } else {
                    m.hlsl_ssbo_mode = 2u;
                }
            } else if (v->storage_class == kScUniform) {
                m.kind = VarKind::UniformBuffer;
            } else if (bt.opcode == kSpvOpTypeSampledImage) {
                m.kind = VarKind::CombinedSampler;
                m.sampler_name = nm + "_sampler";
                if (auto iit = mod_.types.find(bt.sub_type); iit != mod_.types.end() && iit->second.opcode == kSpvOpTypeImage) {
                    m.image_dim = (iit->second.image_dim <= 3u) ? static_cast<SpirvImageDim>(iit->second.image_dim) : SpirvImageDim::Dim2D;
                    m.image_arrayed = (iit->second.image_arrayed != 0u);
                    m.image_format = iit->second.image_format;
                    m.image_scalar = resolve_img_sc(iit->second.sub_type);
                }
                if (lang_ == ShaderTargetLanguage::Glsl460 && arr_sz != 1u) {
                    m.array_cap = std::min<uint32_t>(arr_sz == 0u ? gl_max_sampler_arr_ : arr_sz, gl_max_sampler_arr_);
                }
            } else if (bt.opcode == kSpvOpTypeImage) {
                m.kind = (bt.image_sampled == 2u) ? VarKind::StorageImage : VarKind::SampledImage;
                m.image_dim = (bt.image_dim <= 3u) ? static_cast<SpirvImageDim>(bt.image_dim) : SpirvImageDim::Dim2D;
                m.image_arrayed = (bt.image_arrayed != 0u);
                m.image_format = bt.image_format;
                m.image_scalar = resolve_img_sc(bt.sub_type);
                if (lang_ == ShaderTargetLanguage::Glsl460 && arr_sz != 1u) {
                    m.array_cap = std::min<uint32_t>(arr_sz == 0u ? gl_max_img_arr_ : arr_sz, gl_max_img_arr_);
                }
            } else if (bt.opcode == kSpvOpTypeSampler) {
                m.kind = VarKind::Sampler;
            } else {
                continue;
            }

            vars_[v->result_id] = m;
            binding_var_ids_.push_back(v->result_id);
        }
    }

    std::string builtin_var_expr(uint32_t bi, uint32_t pointee_type_id) const {
        const SpirvTypeDesc td = resolve_type_desc(mod_, pointee_type_id);
        const bool want_int = (td.scalar == SpirvScalarKind::Int);
        const bool want_uint = (td.scalar == SpirvScalarKind::UInt);
        switch (lang_) {
            case ShaderTargetLanguage::Glsl460:
                switch (bi) {
                    case kBiPosition: return "gl_Position";
                    case kBiPointSize: return "gl_PointSize";
                    case kBiVertexId:
                    case kBiVertexIndex: return want_uint ? "uint(gl_VertexID)" : "gl_VertexID";
                    case kBiInstanceId:
                    case kBiInstanceIndex: return want_uint ? "uint(gl_InstanceID)" : "gl_InstanceID";
                    case kBiFragCoord: return "gl_FragCoord";
                    case kBiFrontFacing: return "gl_FrontFacing";
                    case kBiGlobalInvocationId: return want_int ? "ivec3(gl_GlobalInvocationID)" : "gl_GlobalInvocationID";
                    case kBiLocalInvocationId: return want_int ? "ivec3(gl_LocalInvocationID)" : "gl_LocalInvocationID";
                    case kBiWorkgroupId: return want_int ? "ivec3(gl_WorkGroupID)" : "gl_WorkGroupID";
                    case kBiLocalInvocationIndex: return want_int ? "int(gl_LocalInvocationIndex)" : "gl_LocalInvocationIndex";
                    default: return "gl_Position";
                }
            case ShaderTargetLanguage::HlslSm6:
                switch (bi) {
                    case kBiPosition: return "_out.gl_Position";
                    case kBiPointSize: return "_builtin_point_size";
                    case kBiVertexId:
                    case kBiVertexIndex: return want_int ? "int(_in.sv_vertex_id)" : "_in.sv_vertex_id";
                    case kBiInstanceId:
                    case kBiInstanceIndex: return want_int ? "int(_in.sv_instance_id)" : "_in.sv_instance_id";
                    case kBiFragCoord: return "_in.sv_position";
                    case kBiFrontFacing: return "sv_is_front_face";
                    case kBiGlobalInvocationId: return want_int ? "int3(sv_dispatch_thread_id)" : "sv_dispatch_thread_id";
                    case kBiLocalInvocationId: return want_int ? "int3(sv_group_thread_id)" : "sv_group_thread_id";
                    case kBiWorkgroupId: return want_int ? "int3(sv_group_id)" : "sv_group_id";
                    case kBiLocalInvocationIndex: return want_int ? "int(sv_group_index)" : "sv_group_index";
                    default: return "_out.gl_Position";
                }
            case ShaderTargetLanguage::Msl23:
                switch (bi) {
                    case kBiPosition: return "_out.gl_Position";
                    case kBiPointSize: return "_builtin_point_size";
                    case kBiVertexId:
                    case kBiVertexIndex: return want_int ? "int(sv_vertex_id)" : "sv_vertex_id";
                    case kBiInstanceId:
                    case kBiInstanceIndex: return want_int ? "int(sv_instance_id)" : "sv_instance_id";
                    case kBiFragCoord: return "_in.sv_position";
                    case kBiFrontFacing: return "sv_is_front_face";
                    case kBiGlobalInvocationId: return want_int ? "int3(sv_dispatch_thread_id)" : "sv_dispatch_thread_id";
                    case kBiLocalInvocationId: return want_int ? "int3(sv_group_thread_id)" : "sv_group_thread_id";
                    case kBiWorkgroupId: return want_int ? "int3(sv_group_id)" : "sv_group_id";
                    case kBiLocalInvocationIndex: return want_int ? "int(sv_group_index)" : "sv_group_index";
                    default: return "_out.gl_Position";
                }
            case ShaderTargetLanguage::Wgsl:
                switch (bi) {
                    case kBiPosition: return "_out.gl_Position";
                    case kBiPointSize: return "_builtin_point_size";
                    case kBiVertexId:
                    case kBiVertexIndex: return want_int ? "i32(sv_vertex_id)" : "sv_vertex_id";
                    case kBiInstanceId:
                    case kBiInstanceIndex: return want_int ? "i32(sv_instance_id)" : "sv_instance_id";
                    case kBiFragCoord: return "sv_position";
                    case kBiFrontFacing: return "sv_is_front_face";
                    case kBiGlobalInvocationId: return want_int ? "vec3<i32>(sv_dispatch_thread_id)" : "sv_dispatch_thread_id";
                    case kBiLocalInvocationId: return want_int ? "vec3<i32>(sv_group_thread_id)" : "sv_group_thread_id";
                    case kBiWorkgroupId: return want_int ? "vec3<i32>(sv_group_id)" : "sv_group_id";
                    case kBiLocalInvocationIndex: return want_int ? "i32(sv_group_index)" : "sv_group_index";
                    default: return "_out.gl_Position";
                }
        }
        return "gl_Position";
    }

    static bool insn_has_result(uint16_t op) noexcept {
        switch (op) {
            case kSpvOpStore:
            case kSpvOpImageWrite:
            case kSpvOpControlBarrier:
            case kSpvOpMemoryBarrier:
            case kSpvOpBranch:
            case kSpvOpBranchConditional:
            case kSpvOpSwitch:
            case kSpvOpKill:
            case kSpvOpReturn:
            case kSpvOpReturnValue:
            case kSpvOpUnreachable:
            case kSpvOpTerminateInvocation:
            case kSpvOpDemoteToHelperInvocation:
            case kSpvOpSelectionMerge:
            case kSpvOpLoopMerge:
                return false;
            default:
                return true;
        }
    }

    void analyze_function(const SpvFunction& fn) {
        std::unordered_map<uint32_t, uint32_t> def_block;
        std::unordered_map<uint32_t, uint32_t> id_type;

        for (const SpvBasicBlock& bb : fn.blocks) {
            for (const SpvInsn& phi : bb.phis) {
                if (phi.ops.size() < 2u) continue;
                const uint32_t tid = phi.ops[0];
                const uint32_t rid = phi.ops[1];
                def_block[rid] = bb.label_id;
                id_type[rid] = tid;
                phi_vars_[rid] = tid;
                for (size_t k = 2u; k + 1u < phi.ops.size(); k += 2u) {
                    const uint32_t val_id = phi.ops[k];
                    const uint32_t pred_bb = phi.ops[k + 1u];
                    edge_phi_copies_[member_key(pred_bb, bb.label_id)].push_back(PhiCopy{rid, val_id, tid});
                    // Any value consumed by a phi must be pre-declared if defined in another block
                    phi_operand_ids_.insert(val_id);
                }
            }
            for (const SpvInsn& si : bb.insns) {
                if (insn_has_result(si.opcode) && si.ops.size() >= 2u) {
                    const uint32_t tid = si.ops[0];
                    const uint32_t rid = si.ops[1];
                    def_block[rid] = bb.label_id;
                    id_type[rid] = tid;
                }
            }
        }

        // Detect SSA values used in a block other than their defining block (or used in an OpPhi)
        auto mark_use = [&](uint32_t uid, uint32_t use_bb) {
            auto dit = def_block.find(uid);
            if (dit == def_block.end()) return;
            const uint32_t tid = id_type[uid];
            // Never pre-declare pointer, image, sampler, or void SSA IDs
            if (auto tit = mod_.types.find(tid); tit != mod_.types.end()) {
                if (tit->second.opcode == kSpvOpTypePointer || tit->second.opcode == kSpvOpTypeVoid ||
                    is_opaque_resource_type(tid)) {
                    return;
                }
            }
            if (dit->second != use_bb || phi_operand_ids_.contains(uid)) {
                if (!phi_vars_.contains(uid)) {
                    cross_block_ssa_[uid] = tid;
                }
            }
        };

        for (const SpvBasicBlock& bb : fn.blocks) {
            for (const SpvInsn& si : bb.insns) {
                const size_t start_op = insn_has_result(si.opcode) ? 2u : 0u;
                for (size_t k = start_op; k < si.ops.size(); ++k) {
                    if (si.opcode == kSpvOpExtInst && (k == 2u || k == 3u)) continue;
                    if ((si.opcode == kSpvOpVectorShuffle || si.opcode == kSpvOpCompositeExtract) && k >= 4u) continue;
                    if (si.opcode == kSpvOpCompositeInsert && k >= 4u) continue;
                    used_ids_.insert(si.ops[k]);
                    mark_use(si.ops[k], bb.label_id);
                }
            }
            const auto& term = bb.terminator;
            if (term.opcode == kSpvOpBranchConditional && !term.ops.empty()) {
                mark_use(term.ops[0], bb.label_id);
            } else if (term.opcode == kSpvOpSwitch && !term.ops.empty()) {
                mark_use(term.ops[0], bb.label_id);
            } else if (term.opcode == kSpvOpReturnValue && !term.ops.empty()) {
                mark_use(term.ops[0], bb.label_id);
            }
        }
        for (uint32_t uid : phi_operand_ids_) {
            if (auto dit = def_block.find(uid); dit != def_block.end()) {
                const uint32_t tid = id_type[uid];
                if (auto tit = mod_.types.find(tid); tit != mod_.types.end()) {
                    if (tit->second.opcode != kSpvOpTypePointer && !is_opaque_resource_type(tid) &&
                        !phi_vars_.contains(uid)) {
                        cross_block_ssa_[uid] = tid;
                    }
                }
            }
        }

        // Track struct members targeted by OpAtomic* instructions so WGSL declares them as atomic<u32>/atomic<i32>
        std::unordered_map<uint32_t, const SpvInsn*> access_chains;
        std::unordered_set<uint32_t> atomic_ptrs;
        auto is_atomic_op = [](uint16_t opc) noexcept {
            return opc == kSpvOpAtomicExchange || opc == kSpvOpAtomicIAdd || opc == kSpvOpAtomicISub ||
                   opc == kSpvOpAtomicSMin || opc == kSpvOpAtomicUMin || opc == kSpvOpAtomicSMax ||
                   opc == kSpvOpAtomicUMax || opc == kSpvOpAtomicAnd || opc == kSpvOpAtomicOr ||
                   opc == kSpvOpAtomicXor;
        };
        for (const SpvBasicBlock& bb : fn.blocks) {
            for (const SpvInsn& si : bb.insns) {
                if ((si.opcode == kSpvOpAccessChain || si.opcode == kSpvOpInBoundsAccessChain) && si.ops.size() >= 3u) {
                    access_chains[si.ops[1]] = &si;
                } else if (is_atomic_op(si.opcode) && si.ops.size() >= 6u) {
                    atomic_ptrs.insert(si.ops[2]);
                } else if (si.opcode == kSpvOpImageTexelPointer && si.ops.size() >= 4u) {
                    atomic_image_vars_.insert(si.ops[2]);
                }
            }
        }
        auto trace_atomic_chain = [&](uint32_t ptr_id) {
            // Walk pointer chain from root variable through OpAccessChain indices to record (struct_id, member_idx)
            std::vector<const SpvInsn*> chain_stack;
            std::unordered_set<uint32_t> seen;
            uint32_t cur = ptr_id;
            while (access_chains.contains(cur) && seen.insert(cur).second) {
                const SpvInsn* ac = access_chains[cur];
                chain_stack.push_back(ac);
                cur = ac->ops[2];
            }
            if (!mod_.var_by_id.contains(cur)) return;
            uint32_t cur_tid = pointee_of_ptr(mod_.var_by_id.at(cur).ptr_type_id);
            uint64_t last_member_key = UINT64_MAX;
            for (auto it = chain_stack.rbegin(); it != chain_stack.rend(); ++it) {
                const SpvInsn* ac = *it;
                for (size_t k = 3u; k < ac->ops.size(); ++k) {
                    auto tit = mod_.types.find(cur_tid);
                    if (tit == mod_.types.end()) break;
                    const SpvTypeInfo& ti = tit->second;
                    if (ti.opcode == kSpvOpTypeStruct) {
                        const uint32_t midx = resolve_const_u32(mod_, ac->ops[k], 0u);
                        last_member_key = member_key(cur_tid, midx);
                        cur_tid = (midx < ti.members.size()) ? ti.members[midx] : 0u;
                    } else if (ti.opcode == kSpvOpTypeArray || ti.opcode == kSpvOpTypeRuntimeArray ||
                               ti.opcode == kSpvOpTypeVector || ti.opcode == kSpvOpTypeMatrix) {
                        cur_tid = ti.sub_type;
                    } else {
                        break;
                    }
                }
            }
            if (last_member_key != UINT64_MAX) {
                atomic_member_keys_.insert(last_member_key);
            }
        };
        for (uint32_t aptr : atomic_ptrs) {
            trace_atomic_chain(aptr);
        }
    }

    std::string emit_const_expr(uint32_t id, int depth = 0) {
        if (depth > 32) return "0";
        auto it = mod_.constants.find(id);
        if (it == mod_.constants.end()) return "0";
        const SpvConstInfo& c = it->second;
        const SpirvTypeDesc td = resolve_type_desc(mod_, c.type_id);
        switch (c.opcode) {
            case kSpvOpConstantTrue: return "true";
            case kSpvOpConstantFalse: return "false";
            case kSpvOpConstantNull:
            case kSpvOpUndef:
                return format_zero_value(lang_, td);
            case kSpvOpConstant: {
                if (td.scalar == SpirvScalarKind::Float) {
                    const float fv = std::bit_cast<float>(c.raw_u32);
                    return format_float_lit(fv, lang_);
                }
                if (td.scalar == SpirvScalarKind::Int) {
                    const int32_t iv = static_cast<int32_t>(c.raw_u32);
                    return std::to_string(iv);
                }
                return std::format("{}u", c.raw_u32);
            }
            case kSpvOpConstantComposite: {
                std::string args;
                for (size_t i = 0u; i < c.constituents.size(); ++i) {
                    if (i > 0u) args += ", ";
                    const uint32_t elem_id = c.constituents[i];
                    if (mod_.constants.contains(elem_id)) {
                        args += emit_const_expr(elem_id, depth + 1);
                    } else {
                        args += eval_value(elem_id).code;
                    }
                }
                if (td.array_size > 1u) {
                    if (lang_ == ShaderTargetLanguage::Glsl460) {
                        return std::format("{}[{}]({})", format_glsl_type(td), td.array_size, args);
                    }
                    if (lang_ == ShaderTargetLanguage::Wgsl) {
                        return std::format("array<{}, {}>({})", format_wgsl_type(td), td.array_size, args);
                    }
                    return std::format("{{{}}}", args);
                }
                if (td.matrix_cols > 1u && lang_ == ShaderTargetLanguage::HlslSm6) {
                    return std::format("transpose({}({}))", format_hlsl_type(td), args);
                }
                if (td.scalar == SpirvScalarKind::Struct && lang_ == ShaderTargetLanguage::HlslSm6) {
                    return std::format("{{{}}}", args);
                }
                return std::format("{}({})", format_target_type(lang_, td), args);
            }
            default:
                return "0";
        }
    }

    ExprVal eval_value(uint32_t id) {
        if (auto it = exprs_.find(id); it != exprs_.end()) {
            return it->second;
        }
        if (auto pit = phi_vars_.find(id); pit != phi_vars_.end()) {
            return ExprVal{std::format("phi_{}", id), pit->second, false, 0u, "", false, "", ""};
        }
        if (auto cit = mod_.constants.find(id); cit != mod_.constants.end()) {
            return ExprVal{emit_const_expr(id), cit->second.type_id, false, 0u, "", false, "", ""};
        }
        if (auto vit = vars_.find(id); vit != vars_.end()) {
            const VarMeta& vm = vit->second;
            ExprVal ev{};
            ev.type_id = mod_.var_by_id.at(id).ptr_type_id;
            ev.is_pointer = true;
            ev.ptr_base_var_id = id;
            ev.sampler_expr = vm.sampler_name;
            if (vm.kind == VarKind::StageInput && lang_ != ShaderTargetLanguage::Glsl460) {
                if (lang_ == ShaderTargetLanguage::Wgsl) ev.code = "_in." + vm.name;
                else ev.code = "_in." + vm.name;
            } else if (vm.kind == VarKind::StageOutput && lang_ != ShaderTargetLanguage::Glsl460) {
                ev.code = "_out." + vm.name;
            } else {
                ev.code = vm.name;
            }
            return ev;
        }
        return ExprVal{std::format("v_{}", id), 0u, false, 0u, "", false, "", ""};
    }

    void emit_edge_copies(uint32_t from_bb, uint32_t to_bb, std::ostringstream& ss, int indent) {
        auto it = edge_phi_copies_.find(member_key(from_bb, to_bb));
        if (it == edge_phi_copies_.end() || it->second.empty()) return;
        const auto& copies = it->second;
        const std::string pad(static_cast<size_t>(indent * 4), ' ');
        if (copies.size() == 1u) {
            const PhiCopy& pc = copies[0];
            ss << pad << "phi_" << pc.phi_id << " = " << eval_value(pc.val_id).code << ";\n";
            return;
        }
        // Parallel copy via temporaries to avoid read-after-write hazards in loop induction swaps
        const uint32_t tag = ++tmp_counter_;
        for (size_t i = 0u; i < copies.size(); ++i) {
            const PhiCopy& pc = copies[i];
            const SpirvTypeDesc td = resolve_type_desc(mod_, pc.type_id);
            const std::string tname = std::format("_pt_{}_{}", tag, i);
            if (lang_ == ShaderTargetLanguage::Wgsl) {
                ss << pad << "let " << tname << ": " << format_wgsl_type(td) << " = " << eval_value(pc.val_id).code << ";\n";
            } else {
                ss << pad << format_target_type(lang_, td) << " " << tname << " = " << eval_value(pc.val_id).code << ";\n";
            }
        }
        for (size_t i = 0u; i < copies.size(); ++i) {
            const PhiCopy& pc = copies[i];
            ss << pad << "phi_" << pc.phi_id << " = _pt_" << tag << "_" << i << ";\n";
        }
    }

    void bind_ssa(uint32_t result_id, uint32_t type_id, const std::string& rhs,
                  std::ostringstream& ss, int indent) {
        const std::string pad(static_cast<size_t>(indent * 4), ' ');
        const std::string vname = std::format("v_{}", result_id);
        const SpirvTypeDesc td = resolve_type_desc(mod_, type_id);
        if (cross_block_ssa_.contains(result_id)) {
            ss << pad << vname << " = " << rhs << ";\n";
        } else if (lang_ == ShaderTargetLanguage::Wgsl) {
            if (td.array_size > 1u) {
                ss << pad << "let " << vname << ": array<" << format_wgsl_type(td) << ", " << td.array_size << "> = " << rhs << ";\n";
            } else {
                ss << pad << "let " << vname << ": " << format_wgsl_type(td) << " = " << rhs << ";\n";
            }
        } else {
            if (td.array_size > 1u) {
                ss << pad << format_target_type(lang_, td) << " " << vname << "[" << td.array_size << "] = " << rhs << ";\n";
            } else {
                ss << pad << format_target_type(lang_, td) << " " << vname << " = " << rhs << ";\n";
            }
        }
        exprs_[result_id] = ExprVal{vname, type_id, false, 0u, "", false, "", ""};
    }

    std::string translate_access_chain(const SpvInsn& si, ExprVal& out_ev) {
        if (si.ops.size() < 3u) {
            out_ev.code = "0";
            return out_ev.code;
        }
        const uint32_t res_ptr_tid = si.ops[0];
        const uint32_t base_id = si.ops[2];
        const ExprVal base = eval_value(base_id);
        out_ev.type_id = res_ptr_tid;
        out_ev.is_pointer = true;
        out_ev.ptr_base_var_id = base.ptr_base_var_id;
        out_ev.sampler_expr = base.sampler_expr;
        out_ev.is_wgsl_atomic_ptr = base.is_wgsl_atomic_ptr;

        const VarMeta* base_vm = (base.ptr_base_var_id != 0u && base_id == base.ptr_base_var_id &&
                                  vars_.contains(base.ptr_base_var_id))
            ? &vars_.at(base.ptr_base_var_id)
            : nullptr;

        uint32_t cur_tid = pointee_of_ptr(base.type_id);
        std::string expr = base.code;
        std::string samp_expr = base.sampler_expr;

        for (size_t k = 3u; k < si.ops.size(); ++k) {
            const uint32_t idx_id = si.ops[k];
            auto tit = mod_.types.find(cur_tid);
            if (tit == mod_.types.end()) break;
            const SpvTypeInfo& ti = tit->second;

            if (ti.opcode == kSpvOpTypeStruct) {
                const uint32_t midx = resolve_const_u32(mod_, idx_id, 0u);
                const uint32_t m_tid = (midx < ti.members.size()) ? ti.members[midx] : 0u;
                if (lang_ == ShaderTargetLanguage::Wgsl && atomic_member_keys_.contains(member_key(cur_tid, midx))) {
                    out_ev.is_wgsl_atomic_ptr = true;
                }

                // BuiltIn struct member (e.g. gl_PerVertex.gl_Position)
                if (auto bi_it = mod_.member_builtins.find(member_key(cur_tid, midx));
                    bi_it != mod_.member_builtins.end()) {
                    used_builtins_.insert(bi_it->second);
                    expr = builtin_var_expr(bi_it->second, m_tid);
                    cur_tid = m_tid;
                    continue;
                }

                const std::string mname = mod_.clean_member_names.contains(member_key(cur_tid, midx))
                    ? mod_.clean_member_names.at(member_key(cur_tid, midx))
                    : std::format("m_{}", midx);

                // Special layouts for HLSL cbuffer / PushConstants / StructuredBuffer
                if (k == 3u && base_vm != nullptr && lang_ == ShaderTargetLanguage::HlslSm6) {
                    if (base_vm->kind == VarKind::UniformBuffer) {
                        expr = base_vm->name + "_" + mname;
                        cur_tid = m_tid;
                        continue;
                    }
                    if (base_vm->kind == VarKind::PushConstant) {
                        expr = "pc_" + mname;
                        cur_tid = m_tid;
                        continue;
                    }
                    if (base_vm->kind == VarKind::StorageBuffer) {
                        if (base_vm->hlsl_ssbo_mode == 1u) {
                            // StructuredBuffer<ElemT> already represents the single runtime-array member
                            cur_tid = m_tid;
                            continue;
                        }
                        if (base_vm->hlsl_ssbo_mode == 2u) {
                            if (ti.members.size() == 1u) {
                                expr = base_vm->name + "[0]";
                            } else {
                                expr = base_vm->name + "[0]." + mname;
                            }
                            cur_tid = m_tid;
                            continue;
                        }
                    }
                }
                if (k == 3u && base_vm != nullptr && lang_ == ShaderTargetLanguage::Msl23 &&
                    base_vm->kind == VarKind::StorageBuffer) {
                    expr = base_vm->name + "->" + mname;
                    cur_tid = m_tid;
                    continue;
                }

                expr += "." + mname;
                cur_tid = m_tid;
            } else if (ti.opcode == kSpvOpTypeArray || ti.opcode == kSpvOpTypeRuntimeArray) {
                std::string idx_code = eval_value(idx_id).code;
                if (k == 3u && base_vm != nullptr && base_vm->array_cap > 0u &&
                    lang_ == ShaderTargetLanguage::Glsl460) {
                    idx_code = std::format("min(uint({}), {}u)", idx_code, base_vm->array_cap - 1u);
                }
                expr = std::format("{}[{}]", expr, idx_code);
                if (!samp_expr.empty()) {
                    samp_expr = std::format("{}[{}]", samp_expr, idx_code);
                }
                cur_tid = ti.sub_type;
            } else if (ti.opcode == kSpvOpTypeMatrix) {
                const std::string idx_code = eval_value(idx_id).code;
                if (lang_ == ShaderTargetLanguage::HlslSm6) {
                    // Column access on column-major HLSL matrix
                    out_ev.is_hlsl_mat_col_ptr = true;
                    out_ev.hlsl_mat_expr = expr;
                    out_ev.hlsl_mat_col_idx = idx_code;
                }
                expr = std::format("{}[{}]", expr, idx_code);
                cur_tid = ti.sub_type;
            } else if (ti.opcode == kSpvOpTypeVector) {
                if (mod_.constants.contains(idx_id)) {
                    const uint32_t cidx = resolve_const_u32(mod_, idx_id, 0u);
                    static constexpr char kSwiz[4] = {'x', 'y', 'z', 'w'};
                    if (out_ev.is_hlsl_mat_col_ptr && lang_ == ShaderTargetLanguage::HlslSm6) {
                        expr = std::format("{}[{}][{}]", out_ev.hlsl_mat_expr, cidx, out_ev.hlsl_mat_col_idx);
                        out_ev.is_hlsl_mat_col_ptr = false;
                    } else {
                        expr += ".";
                        expr.push_back(kSwiz[std::min<uint32_t>(cidx, 3u)]);
                    }
                } else {
                    const std::string idx_code = eval_value(idx_id).code;
                    if (out_ev.is_hlsl_mat_col_ptr && lang_ == ShaderTargetLanguage::HlslSm6) {
                        expr = std::format("{}[{}][{}]", out_ev.hlsl_mat_expr, idx_code, out_ev.hlsl_mat_col_idx);
                        out_ev.is_hlsl_mat_col_ptr = false;
                    } else {
                        expr = std::format("{}[{}]", expr, idx_code);
                    }
                }
                cur_tid = ti.sub_type;
            } else {
                break;
            }
        }
        out_ev.code = expr;
        out_ev.sampler_expr = samp_expr;
        return expr;
    }

    std::string hlsl_extract_mat_col(const std::string& mat_expr, const std::string& col_idx, uint32_t rows) const {
        if (rows == 2u) return std::format("float2({0}[0][{1}], {0}[1][{1}])", mat_expr, col_idx);
        if (rows == 3u) return std::format("float3({0}[0][{1}], {0}[1][{1}], {0}[2][{1}])", mat_expr, col_idx);
        return std::format("float4({0}[0][{1}], {0}[1][{1}], {0}[2][{1}], {0}[3][{1}])", mat_expr, col_idx);
    }

    std::string translate_ext_inst(const SpvInsn& si, uint32_t res_tid) {
        if (si.ops.size() < 4u) return format_zero_value(lang_, resolve_type_desc(mod_, res_tid));
        const uint32_t ext_op = si.ops[3];
        auto arg = [&](size_t idx) -> std::string {
            return (4u + idx < si.ops.size()) ? eval_value(si.ops[4u + idx]).code : "0.0";
        };
        const SpirvTypeDesc rtd = resolve_type_desc(mod_, res_tid);
        const bool is_hlsl = (lang_ == ShaderTargetLanguage::HlslSm6);
        const bool is_msl = (lang_ == ShaderTargetLanguage::Msl23);
        const bool is_wgsl = (lang_ == ShaderTargetLanguage::Wgsl);

        switch (ext_op) {
            case 4u:  return std::format("abs({})", arg(0));       // FAbs
            case 5u:  return std::format("abs({})", arg(0));       // SAbs
            case 6u:  return std::format("sign({})", arg(0));      // FSign
            case 7u:  return std::format("sign({})", arg(0));      // SSign
            case 8u:  return std::format("floor({})", arg(0));     // Floor
            case 9u:  return std::format("ceil({})", arg(0));      // Ceil
            case 10u: return std::format("{}({})", is_hlsl ? "frac" : "fract", arg(0)); // Fract
            case 11u: return std::format("trunc({})", arg(0));     // Trunc
            case 12u: return std::format("round({})", arg(0));     // Round
            case 13u: return std::format("sin({})", arg(0));       // Sin
            case 14u: return std::format("cos({})", arg(0));       // Cos
            case 15u: return std::format("tan({})", arg(0));       // Tan
            case 16u: return std::format("asin({})", arg(0));      // Asin
            case 17u: return std::format("acos({})", arg(0));      // Acos
            case 18u: return std::format("atan({})", arg(0));      // Atan
            case 26u: return std::format("pow({}, {})", arg(0), arg(1));   // Pow
            case 27u: return std::format("exp({})", arg(0));       // Exp
            case 28u: return std::format("log({})", arg(0));       // Log
            case 29u: return std::format("exp2({})", arg(0));      // Exp2
            case 30u: return std::format("log2({})", arg(0));      // Log2
            case 31u: return std::format("sqrt({})", arg(0));      // Sqrt
            case 32u: return std::format("{}({})", (is_hlsl || is_msl) ? "rsqrt" : (is_wgsl ? "inverseSqrt" : "inversesqrt"), arg(0)); // InverseSqrt
            case 33u: return std::format("determinant({})", arg(0)); // Determinant
            case 34u: { // MatrixInverse
                if (lang_ == ShaderTargetLanguage::Glsl460) {
                    return std::format("inverse({})", arg(0));
                }
                if (rtd.matrix_cols == 3u) {
                    need_helper_inv3_ = true;
                    return std::format("stratum_inverse3({})", arg(0));
                }
                need_helper_inv4_ = true;
                return std::format("stratum_inverse4({})", arg(0));
            }
            case 37u: case 38u: case 39u: return std::format("min({}, {})", arg(0), arg(1)); // FMin/UMin/SMin
            case 40u: case 41u: case 42u: return std::format("max({}, {})", arg(0), arg(1)); // FMax/UMax/SMax
            case 43u: case 44u: case 45u: return std::format("clamp({}, {}, {})", arg(0), arg(1), arg(2)); // Clamp
            case 46u: return std::format("{}({}, {}, {})", is_hlsl ? "lerp" : "mix", arg(0), arg(1), arg(2)); // FMix
            case 48u: return std::format("step({}, {})", arg(0), arg(1));  // Step
            case 49u: return std::format("smoothstep({}, {}, {})", arg(0), arg(1), arg(2)); // SmoothStep
            case 56u: { // PackSnorm2x16
                if (lang_ == ShaderTargetLanguage::Glsl460) return std::format("packSnorm2x16({})", arg(0));
                if (is_wgsl) return std::format("pack2x16snorm({})", arg(0));
                need_helper_pack_snorm_ = true;
                return std::format("stratum_pack_snorm2x16({})", arg(0));
            }
            case 60u: { // UnpackSnorm2x16
                if (lang_ == ShaderTargetLanguage::Glsl460) return std::format("unpackSnorm2x16({})", arg(0));
                if (is_wgsl) return std::format("unpack2x16snorm({})", arg(0));
                need_helper_unpack_snorm_ = true;
                return std::format("stratum_unpack_snorm2x16({})", arg(0));
            }
            case 62u: { // UnpackHalf2x16
                if (lang_ == ShaderTargetLanguage::Glsl460) return std::format("unpackHalf2x16({})", arg(0));
                if (is_wgsl) return std::format("unpack2x16float({})", arg(0));
                need_helper_unpack_half_ = true;
                return std::format("stratum_unpack_half2x16({})", arg(0));
            }
            case 64u: { // UnpackUnorm4x8
                if (lang_ == ShaderTargetLanguage::Glsl460) return std::format("unpackUnorm4x8({})", arg(0));
                if (is_wgsl) return std::format("unpack4x8unorm({})", arg(0));
                need_helper_unpack_unorm4_ = true;
                return std::format("stratum_unpack_unorm4x8({})", arg(0));
            }
            case 66u: return std::format("length({})", arg(0));    // Length
            case 67u: return std::format("distance({}, {})", arg(0), arg(1)); // Distance
            case 68u: return std::format("cross({}, {})", arg(0), arg(1));    // Cross
            case 69u: return std::format("normalize({})", arg(0)); // Normalize
            case 70u: return std::format("faceforward({}, {}, {})", arg(0), arg(1), arg(2)); // FaceForward
            case 71u: return std::format("reflect({}, {})", arg(0), arg(1));  // Reflect
            case 72u: return std::format("refract({}, {}, {})", arg(0), arg(1), arg(2)); // Refract
            case 79u: return std::format("fma({}, {}, {})", arg(0), arg(1), arg(2)); // Fma
            default:
                return format_zero_value(lang_, rtd);
        }
    }

    void translate_insn(const SpvInsn& si, std::ostringstream& ss, int indent) {
        ++translated_insn_count_;
        const std::string pad(static_cast<size_t>(indent * 4), ' ');
        const uint16_t op = si.opcode;

        // Zero-result side-effecting instructions
        if (op == kSpvOpStore && si.ops.size() >= 2u) {
            const ExprVal ptr = eval_value(si.ops[0]);
            const uint32_t val_id = si.ops[1];
            const ExprVal val = eval_value(val_id);
            if (lang_ == ShaderTargetLanguage::HlslSm6 || lang_ == ShaderTargetLanguage::Msl23) {
                if (auto cit = mod_.constants.find(val_id);
                    cit != mod_.constants.end() && cit->second.opcode == kSpvOpConstantComposite) {
                    const SpirvTypeDesc vtd = resolve_type_desc(mod_, cit->second.type_id);
                    if (vtd.array_size > 1u) {
                        for (size_t ci = 0u; ci < cit->second.constituents.size(); ++ci) {
                            ss << pad << ptr.code << "[" << ci << "] = "
                               << eval_value(cit->second.constituents[ci]).code << ";\n";
                        }
                        return;
                    }
                }
            }
            if (ptr.is_hlsl_mat_col_ptr && lang_ == ShaderTargetLanguage::HlslSm6) {
                const uint32_t rows = resolve_type_desc(mod_, val.type_id).vector_size;
                for (uint32_t r = 0u; r < rows; ++r) {
                    ss << pad << ptr.hlsl_mat_expr << "[" << r << "][" << ptr.hlsl_mat_col_idx << "] = "
                       << val.code << "[" << r << "];\n";
                }
            } else if (ptr.is_wgsl_atomic_ptr && lang_ == ShaderTargetLanguage::Wgsl) {
                ss << pad << "atomicStore(&(" << ptr.code << "), " << val.code << ");\n";
            } else {
                ss << pad << ptr.code << " = " << val.code << ";\n";
            }
            return;
        }
        if (op == kSpvOpImageWrite && si.ops.size() >= 3u) {
            const ExprVal img = eval_value(si.ops[0]);
            const ExprVal coord = eval_value(si.ops[1]);
            const ExprVal texel = eval_value(si.ops[2]);
            if (lang_ == ShaderTargetLanguage::Glsl460) {
                ss << pad << "imageStore(" << img.code << ", " << coord.code << ", " << texel.code << ");\n";
            } else if (lang_ == ShaderTargetLanguage::HlslSm6) {
                ss << pad << img.code << "[" << coord.code << "] = " << texel.code
                   << (atomic_image_vars_.contains(img.ptr_base_var_id) ? ".x;\n" : ";\n");
            } else if (lang_ == ShaderTargetLanguage::Msl23) {
                const SpirvTypeDesc ctd = resolve_type_desc(mod_, coord.type_id);
                const std::string ucoord = (ctd.vector_size == 3u) ? std::format("uint3({})", coord.code)
                                                                   : std::format("uint2({})", coord.code);
                ss << pad << img.code << ".write(" << texel.code << ", " << ucoord << ");\n";
            } else {
                ss << pad << "textureStore(" << img.code << ", " << coord.code << ", " << texel.code << ");\n";
            }
            return;
        }
        if (op == kSpvOpDemoteToHelperInvocation) {
            if (lang_ == ShaderTargetLanguage::Msl23) ss << pad << "discard_fragment();\n";
            else ss << pad << "discard;\n";
            return;
        }
        if (op == kSpvOpControlBarrier || op == kSpvOpMemoryBarrier) {
            if (lang_ == ShaderTargetLanguage::Glsl460) ss << pad << "barrier();\n";
            else if (lang_ == ShaderTargetLanguage::HlslSm6) ss << pad << "GroupMemoryBarrierWithGroupSync();\n";
            else if (lang_ == ShaderTargetLanguage::Msl23) ss << pad << "threadgroup_barrier(mem_flags::mem_threadgroup);\n";
            else ss << pad << "workgroupBarrier();\n";
            return;
        }

        if (!insn_has_result(op) || si.ops.size() < 2u) return;
        const uint32_t res_tid = si.ops[0];
        const uint32_t res_id = si.ops[1];
        const SpirvTypeDesc rtd = resolve_type_desc(mod_, res_tid);

        // Pointer / opaque handle aliasing (never emit local copies for pointers/samplers/images!)
        if (op == kSpvOpAccessChain || op == kSpvOpInBoundsAccessChain) {
            ExprVal ev{};
            (void)translate_access_chain(si, ev);
            exprs_[res_id] = std::move(ev);
            return;
        }
        if (op == kSpvOpImageTexelPointer && si.ops.size() >= 4u) {
            const ExprVal img = eval_value(si.ops[2]);
            const ExprVal coord = eval_value(si.ops[3]);
            texel_pointers_[res_id] = TexelPointer{img.code, coord.code, resolve_type_desc(mod_, coord.type_id).vector_size};
            exprs_[res_id] = ExprVal{std::format("{}[{}]", img.code, coord.code), res_tid, true, 0u, "", false, "", ""};
            return;
        }
        if (op == kSpvOpLoad && si.ops.size() >= 3u) {
            const ExprVal ptr = eval_value(si.ops[2]);
            if (is_opaque_resource_type(res_tid)) {
                ExprVal ev = ptr;
                ev.type_id = res_tid;
                ev.is_pointer = false;
                exprs_[res_id] = std::move(ev);
                return;
            }
            std::string load_expr = ptr.code;
            if (ptr.is_hlsl_mat_col_ptr && lang_ == ShaderTargetLanguage::HlslSm6) {
                load_expr = hlsl_extract_mat_col(ptr.hlsl_mat_expr, ptr.hlsl_mat_col_idx, rtd.vector_size);
            } else if (ptr.is_wgsl_atomic_ptr && lang_ == ShaderTargetLanguage::Wgsl) {
                load_expr = std::format("atomicLoad(&({}))", ptr.code);
            }
            bind_ssa(res_id, res_tid, load_expr, ss, indent);
            return;
        }
        if (op == kSpvOpImage && si.ops.size() >= 3u) {
            ExprVal ev = eval_value(si.ops[2]);
            ev.type_id = res_tid;
            exprs_[res_id] = std::move(ev);
            return;
        }
        if (op == kSpvOpSampledImage && si.ops.size() >= 4u) {
            ExprVal ev = eval_value(si.ops[2]);
            ev.type_id = res_tid;
            ev.sampler_expr = eval_value(si.ops[3]).code;
            exprs_[res_id] = std::move(ev);
            return;
        }
        if (op == kSpvOpCopyObject && si.ops.size() >= 3u) {
            exprs_[res_id] = eval_value(si.ops[2]);
            return;
        }
        if (op == kSpvOpCopyLogical && si.ops.size() >= 3u) {
            const ExprVal src = eval_value(si.ops[2]);
            const std::string vname = std::format("v_{}", res_id);
            if (!cross_block_ssa_.contains(res_id)) {
                const std::string type = format_target_type(lang_, rtd);
                if (lang_ == ShaderTargetLanguage::Wgsl) {
                    ss << pad << "var " << vname << ": "
                       << (rtd.array_size > 1u ? std::format("array<{}, {}>", type, rtd.array_size) : type) << ";\n";
                } else {
                    ss << pad << type << " " << vname
                       << (rtd.array_size > 1u ? std::format("[{}]", rtd.array_size) : std::string{}) << ";\n";
                }
            }
            emit_logical_copy(vname, res_tid, src.code, src.type_id, ss, indent, 0u);
            exprs_[res_id] = ExprVal{vname, res_tid, false, 0u, "", false, "", ""};
            return;
        }

        // Image queries & sampling
        if ((op == kSpvOpImageQuerySize || op == kSpvOpImageQuerySizeLod) && si.ops.size() >= 3u) {
            const ExprVal img = eval_value(si.ops[2]);
            const VarMeta* vm = (img.ptr_base_var_id != 0u && vars_.contains(img.ptr_base_var_id))
                ? &vars_.at(img.ptr_base_var_id)
                : nullptr;
            const bool is_storage = (vm != nullptr && vm->kind == VarKind::StorageImage);
            if (lang_ == ShaderTargetLanguage::Glsl460) {
                const std::string call = is_storage
                    ? std::format("imageSize({})", img.code)
                    : std::format("textureSize({}, {})", img.code, (op == kSpvOpImageQuerySizeLod && si.ops.size() >= 4u) ? eval_value(si.ops[3]).code : "0");
                bind_ssa(res_id, res_tid, call, ss, indent);
            } else if (lang_ == ShaderTargetLanguage::HlslSm6) {
                const uint32_t tag = ++tmp_counter_;
                if (rtd.vector_size == 3u) {
                    ss << pad << "uint _qsz_x" << tag << ", _qsz_y" << tag << ", _qsz_z" << tag << ";\n";
                    ss << pad << img.code << ".GetDimensions(_qsz_x" << tag << ", _qsz_y" << tag << ", _qsz_z" << tag << ");\n";
                    bind_ssa(res_id, res_tid, std::format("{}((_qsz_x{}), (_qsz_y{}), (_qsz_z{}))", format_hlsl_type(rtd), tag, tag, tag), ss, indent);
                } else {
                    ss << pad << "uint _qsz_x" << tag << ", _qsz_y" << tag << ";\n";
                    ss << pad << img.code << ".GetDimensions(_qsz_x" << tag << ", _qsz_y" << tag << ");\n";
                    bind_ssa(res_id, res_tid, std::format("{}((_qsz_x{}), (_qsz_y{}))", format_hlsl_type(rtd), tag, tag), ss, indent);
                }
            } else if (lang_ == ShaderTargetLanguage::Msl23) {
                const std::string c = (rtd.vector_size == 3u)
                    ? std::format("{0}(int({1}.get_width()), int({1}.get_height()), int({1}.get_depth()))", format_msl_type(rtd), img.code)
                    : std::format("{0}(int({1}.get_width()), int({1}.get_height()))", format_msl_type(rtd), img.code);
                bind_ssa(res_id, res_tid, c, ss, indent);
            } else {
                bind_ssa(res_id, res_tid, std::format("{}(textureDimensions({}))", format_wgsl_type(rtd), img.code), ss, indent);
            }
            return;
        }

        if (op == kSpvOpImageSampleImplicitLod && si.ops.size() >= 4u) {
            const ExprVal samp = eval_value(si.ops[2]);
            const ExprVal coord = eval_value(si.ops[3]);
            const std::string sname = samp.sampler_expr.empty() ? (samp.code + "_sampler") : samp.sampler_expr;
            std::string rhs;
            if (lang_ == ShaderTargetLanguage::Glsl460) {
                rhs = std::format("texture({}, {})", samp.code, coord.code);
            } else if (lang_ == ShaderTargetLanguage::HlslSm6) {
                rhs = std::format("{}.Sample({}, {})", samp.code, sname, coord.code);
            } else if (lang_ == ShaderTargetLanguage::Msl23) {
                rhs = std::format("{}.sample({}, {})", samp.code, sname, coord.code);
            } else {
                rhs = std::format("textureSample({}, {}, {})", samp.code, sname, coord.code);
            }
            bind_ssa(res_id, res_tid, rhs, ss, indent);
            return;
        }

        if (op == kSpvOpImageSampleExplicitLod && si.ops.size() >= 6u) {
            const ExprVal samp = eval_value(si.ops[2]);
            const ExprVal coord = eval_value(si.ops[3]);
            const ExprVal lod = eval_value(si.ops[5]);
            const std::string sname = samp.sampler_expr.empty() ? (samp.code + "_sampler") : samp.sampler_expr;
            std::string rhs;
            if (lang_ == ShaderTargetLanguage::Glsl460) {
                rhs = std::format("textureLod({}, {}, {})", samp.code, coord.code, lod.code);
            } else if (lang_ == ShaderTargetLanguage::HlslSm6) {
                rhs = std::format("{}.SampleLevel({}, {}, {})", samp.code, sname, coord.code, lod.code);
            } else if (lang_ == ShaderTargetLanguage::Msl23) {
                rhs = std::format("{}.sample({}, {}, level({}))", samp.code, sname, coord.code, lod.code);
            } else {
                rhs = std::format("textureSampleLevel({}, {}, {}, {})", samp.code, sname, coord.code, lod.code);
            }
            bind_ssa(res_id, res_tid, rhs, ss, indent);
            return;
        }

        if ((op == kSpvOpImageFetch || op == kSpvOpImageRead) && si.ops.size() >= 4u) {
            const ExprVal img = eval_value(si.ops[2]);
            const ExprVal coord = eval_value(si.ops[3]);
            const std::string lod = (si.ops.size() >= 6u) ? eval_value(si.ops[5]).code : "0";
            std::string rhs;
            if (lang_ == ShaderTargetLanguage::Glsl460) {
                rhs = (op == kSpvOpImageRead)
                    ? std::format("imageLoad({}, {})", img.code, coord.code)
                    : std::format("texelFetch({}, {}, {})", img.code, coord.code, lod);
            } else if (lang_ == ShaderTargetLanguage::HlslSm6) {
                if (op == kSpvOpImageRead && atomic_image_vars_.contains(img.ptr_base_var_id)) {
                    rhs = std::format("{}({}[{}], 0, 0, 1)", format_hlsl_type(rtd), img.code, coord.code);
                } else if (op == kSpvOpImageRead) {
                    rhs = std::format("{}[{}]", img.code, coord.code);
                } else {
                    const SpirvTypeDesc ctd = resolve_type_desc(mod_, coord.type_id);
                    rhs = (ctd.vector_size == 3u)
                        ? std::format("{}.Load(int4({}, {}))", img.code, coord.code, lod)
                        : std::format("{}.Load(int3({}, {}))", img.code, coord.code, lod);
                }
            } else if (lang_ == ShaderTargetLanguage::Msl23) {
                const SpirvTypeDesc ctd = resolve_type_desc(mod_, coord.type_id);
                const std::string uc = (ctd.vector_size == 3u) ? std::format("uint3({})", coord.code) : std::format("uint2({})", coord.code);
                rhs = (op == kSpvOpImageRead)
                    ? std::format("{}.read({})", img.code, uc)
                    : std::format("{}.read({}, uint({}))", img.code, uc, lod);
            } else {
                rhs = std::format("textureLoad({}, {}, {})", img.code, coord.code, lod);
            }
            bind_ssa(res_id, res_tid, rhs, ss, indent);
            return;
        }

        // Atomic ops
        if ((op == kSpvOpAtomicIAdd || op == kSpvOpAtomicISub || op == kSpvOpAtomicSMin ||
             op == kSpvOpAtomicUMin || op == kSpvOpAtomicSMax || op == kSpvOpAtomicUMax ||
             op == kSpvOpAtomicAnd || op == kSpvOpAtomicOr || op == kSpvOpAtomicXor ||
             op == kSpvOpAtomicExchange) && si.ops.size() >= 6u) {
            const ExprVal ptr = eval_value(si.ops[2]);
            const ExprVal val = eval_value(si.ops[5]);
            const auto texel = texel_pointers_.find(si.ops[2]);
            if (texel != texel_pointers_.end() && lang_ != ShaderTargetLanguage::HlslSm6) {
                emit_image_atomic(op, texel->second, val.code, res_id, res_tid, ss, indent);
                return;
            }
            if (lang_ == ShaderTargetLanguage::Glsl460) {
                const char* fn_nm = "atomicAdd";
                if (op == kSpvOpAtomicSMin || op == kSpvOpAtomicUMin) fn_nm = "atomicMin";
                else if (op == kSpvOpAtomicSMax || op == kSpvOpAtomicUMax) fn_nm = "atomicMax";
                else if (op == kSpvOpAtomicAnd) fn_nm = "atomicAnd";
                else if (op == kSpvOpAtomicOr) fn_nm = "atomicOr";
                else if (op == kSpvOpAtomicXor) fn_nm = "atomicXor";
                else if (op == kSpvOpAtomicExchange) fn_nm = "atomicExchange";
                const std::string rhs = (op == kSpvOpAtomicISub)
                    ? std::format("atomicAdd({}, -({}))", ptr.code, val.code)
                    : std::format("{}({}, {})", fn_nm, ptr.code, val.code);
                bind_ssa(res_id, res_tid, rhs, ss, indent);
            } else if (lang_ == ShaderTargetLanguage::HlslSm6) {
                const char* fn_nm = "InterlockedAdd";
                if (op == kSpvOpAtomicSMin || op == kSpvOpAtomicUMin) fn_nm = "InterlockedMin";
                else if (op == kSpvOpAtomicSMax || op == kSpvOpAtomicUMax) fn_nm = "InterlockedMax";
                else if (op == kSpvOpAtomicAnd) fn_nm = "InterlockedAnd";
                else if (op == kSpvOpAtomicOr) fn_nm = "InterlockedOr";
                else if (op == kSpvOpAtomicXor) fn_nm = "InterlockedXor";
                else if (op == kSpvOpAtomicExchange) fn_nm = "InterlockedExchange";
                const std::string vname = std::format("v_{}", res_id);
                if (!cross_block_ssa_.contains(res_id)) {
                    ss << pad << format_hlsl_type(rtd) << " " << vname << " = 0;\n";
                }
                ss << pad << fn_nm << "(" << ptr.code << ", " << val.code << ", " << vname << ");\n";
                exprs_[res_id] = ExprVal{vname, res_tid, false, 0u, "", false, "", ""};
            } else if (lang_ == ShaderTargetLanguage::Msl23) {
                const char* fn_nm = "atomic_fetch_add_explicit";
                if (op == kSpvOpAtomicISub) fn_nm = "atomic_fetch_sub_explicit";
                else if (op == kSpvOpAtomicSMin || op == kSpvOpAtomicUMin) fn_nm = "atomic_fetch_min_explicit";
                else if (op == kSpvOpAtomicSMax || op == kSpvOpAtomicUMax) fn_nm = "atomic_fetch_max_explicit";
                else if (op == kSpvOpAtomicAnd) fn_nm = "atomic_fetch_and_explicit";
                else if (op == kSpvOpAtomicOr) fn_nm = "atomic_fetch_or_explicit";
                else if (op == kSpvOpAtomicXor) fn_nm = "atomic_fetch_xor_explicit";
                else if (op == kSpvOpAtomicExchange) fn_nm = "atomic_exchange_explicit";
                const std::string atype = (rtd.scalar == SpirvScalarKind::Int) ? "atomic_int" : "atomic_uint";
                bind_ssa(res_id, res_tid,
                         std::format("{}(reinterpret_cast<device {}*>(&({})), {}, memory_order_relaxed)", fn_nm, atype, ptr.code, val.code),
                         ss, indent);
            } else {
                const char* fn_nm = "atomicAdd";
                if (op == kSpvOpAtomicISub) fn_nm = "atomicSub";
                else if (op == kSpvOpAtomicSMin || op == kSpvOpAtomicUMin) fn_nm = "atomicMin";
                else if (op == kSpvOpAtomicSMax || op == kSpvOpAtomicUMax) fn_nm = "atomicMax";
                else if (op == kSpvOpAtomicAnd) fn_nm = "atomicAnd";
                else if (op == kSpvOpAtomicOr) fn_nm = "atomicOr";
                else if (op == kSpvOpAtomicXor) fn_nm = "atomicXor";
                else if (op == kSpvOpAtomicExchange) fn_nm = "atomicExchange";
                bind_ssa(res_id, res_tid, std::format("{}(&({}), {})", fn_nm, ptr.code, val.code), ss, indent);
            }
            return;
        }

        // Standard expression instructions
        std::string rhs;
        switch (op) {
            case kSpvOpExtInst:
                rhs = translate_ext_inst(si, res_tid);
                break;

            case kSpvOpCompositeConstruct: {
                std::string args;
                for (size_t k = 2u; k < si.ops.size(); ++k) {
                    if (k > 2u) args += ", ";
                    args += eval_value(si.ops[k]).code;
                }
                if (rtd.matrix_cols > 1u && lang_ == ShaderTargetLanguage::HlslSm6) {
                    rhs = std::format("transpose({}({}))", format_hlsl_type(rtd), args);
                } else if (rtd.scalar == SpirvScalarKind::Struct && lang_ == ShaderTargetLanguage::HlslSm6) {
                    rhs = std::format("{{{}}}", args);
                } else if (rtd.array_size > 1u) {
                    if (lang_ == ShaderTargetLanguage::Glsl460) {
                        rhs = std::format("{}[{}]({})", format_glsl_type(rtd), rtd.array_size, args);
                    } else if (lang_ == ShaderTargetLanguage::Wgsl) {
                        rhs = std::format("array<{}, {}>({})", format_wgsl_type(rtd), rtd.array_size, args);
                    } else {
                        rhs = std::format("{{{}}}", args);
                    }
                } else {
                    rhs = std::format("{}({})", format_target_type(lang_, rtd), args);
                }
                break;
            }

            case kSpvOpCompositeExtract: {
                const ExprVal comp = eval_value(si.ops[2]);
                uint32_t cur_tid = comp.type_id;
                std::string expr = comp.code;
                for (size_t k = 3u; k < si.ops.size(); ++k) {
                    const uint32_t idx = si.ops[k];
                    auto tit = mod_.types.find(cur_tid);
                    if (tit == mod_.types.end()) break;
                    const SpvTypeInfo& ti = tit->second;
                    if (ti.opcode == kSpvOpTypeVector) {
                        static constexpr char kSwiz[4] = {'x', 'y', 'z', 'w'};
                        expr += ".";
                        expr.push_back(kSwiz[std::min<uint32_t>(idx, 3u)]);
                        cur_tid = ti.sub_type;
                    } else if (ti.opcode == kSpvOpTypeMatrix) {
                        if (lang_ == ShaderTargetLanguage::HlslSm6) {
                            const uint32_t rows = resolve_type_desc(mod_, ti.sub_type).vector_size;
                            if (k + 1u < si.ops.size()) {
                                const uint32_t row_idx = si.ops[++k];
                                expr = std::format("{}[{}][{}]", expr, row_idx, idx);
                                auto vit = mod_.types.find(ti.sub_type);
                                cur_tid = (vit != mod_.types.end()) ? vit->second.sub_type : 0u;
                                continue;
                            }
                            expr = hlsl_extract_mat_col(expr, std::to_string(idx), rows);
                        } else {
                            expr = std::format("{}[{}]", expr, idx);
                        }
                        cur_tid = ti.sub_type;
                    } else if (ti.opcode == kSpvOpTypeArray) {
                        expr = std::format("{}[{}]", expr, idx);
                        cur_tid = ti.sub_type;
                    } else if (ti.opcode == kSpvOpTypeStruct) {
                        const std::string mn = mod_.clean_member_names.contains(member_key(cur_tid, idx))
                            ? mod_.clean_member_names.at(member_key(cur_tid, idx))
                            : std::format("m_{}", idx);
                        expr += "." + mn;
                        cur_tid = (idx < ti.members.size()) ? ti.members[idx] : 0u;
                    }
                }
                rhs = expr;
                break;
            }

            case kSpvOpCompositeInsert: {
                const ExprVal obj = eval_value(si.ops[2]);
                const ExprVal comp = eval_value(si.ops[3]);
                const std::string vname = std::format("v_{}", res_id);
                if (cross_block_ssa_.contains(res_id)) {
                    ss << pad << vname << " = " << comp.code << ";\n";
                } else if (lang_ == ShaderTargetLanguage::Wgsl) {
                    ss << pad << "var " << vname << ": " << format_wgsl_type(rtd) << " = " << comp.code << ";\n";
                } else {
                    ss << pad << format_target_type(lang_, rtd) << " " << vname << " = " << comp.code << ";\n";
                }
                uint32_t cur_tid = res_tid;
                std::string lhs = vname;
                for (size_t k = 4u; k < si.ops.size(); ++k) {
                    const uint32_t idx = si.ops[k];
                    auto tit = mod_.types.find(cur_tid);
                    if (tit == mod_.types.end()) break;
                    const SpvTypeInfo& ti = tit->second;
                    if (ti.opcode == kSpvOpTypeVector) {
                        static constexpr char kSwiz[4] = {'x', 'y', 'z', 'w'};
                        lhs += ".";
                        lhs.push_back(kSwiz[std::min<uint32_t>(idx, 3u)]);
                        cur_tid = ti.sub_type;
                    } else if (ti.opcode == kSpvOpTypeStruct) {
                        const std::string mn = mod_.clean_member_names.contains(member_key(cur_tid, idx))
                            ? mod_.clean_member_names.at(member_key(cur_tid, idx))
                            : std::format("m_{}", idx);
                        lhs += "." + mn;
                        cur_tid = (idx < ti.members.size()) ? ti.members[idx] : 0u;
                    } else {
                        lhs = std::format("{}[{}]", lhs, idx);
                        cur_tid = ti.sub_type;
                    }
                }
                ss << pad << lhs << " = " << obj.code << ";\n";
                exprs_[res_id] = ExprVal{vname, res_tid, false, 0u, "", false, "", ""};
                return;
            }

            case kSpvOpVectorShuffle: {
                const ExprVal v1 = eval_value(si.ops[2]);
                const ExprVal v2 = eval_value(si.ops[3]);
                const uint32_t v1_len = std::max<uint32_t>(1u, resolve_type_desc(mod_, v1.type_id).vector_size);
                static constexpr char kSwiz[4] = {'x', 'y', 'z', 'w'};
                bool all_v1 = true;
                std::string swiz;
                std::string args;
                for (size_t k = 4u; k < si.ops.size(); ++k) {
                    const uint32_t c = si.ops[k];
                    if (k > 4u) args += ", ";
                    if (c == 0xFFFFFFFFu) {
                        all_v1 = false;
                        args += format_zero_value(lang_, SpirvTypeDesc{rtd.scalar, rtd.bit_width, 1u, 1u, 1u, ""});
                    } else if (c < v1_len) {
                        swiz.push_back(kSwiz[std::min<uint32_t>(c, 3u)]);
                        args += std::format("{}.{}", v1.code, kSwiz[std::min<uint32_t>(c, 3u)]);
                    } else {
                        all_v1 = false;
                        const uint32_t c2 = c - v1_len;
                        args += std::format("{}.{}", v2.code, kSwiz[std::min<uint32_t>(c2, 3u)]);
                    }
                }
                rhs = all_v1 ? std::format("{}.{}", v1.code, swiz)
                             : std::format("{}({})", format_target_type(lang_, rtd), args);
                break;
            }

            case kSpvOpVectorExtractDynamic: {
                rhs = std::format("{}[{}]", eval_value(si.ops[2]).code, eval_value(si.ops[3]).code);
                break;
            }
            case kSpvOpTranspose: {
                rhs = std::format("transpose({})", eval_value(si.ops[2]).code);
                break;
            }

            // Conversions & bitcasts
            case kSpvOpConvertFToU:
            case kSpvOpConvertFToS:
            case kSpvOpConvertSToF:
            case kSpvOpConvertUToF:
            case kSpvOpUConvert:
            case kSpvOpSConvert:
            case kSpvOpFConvert:
                rhs = std::format("{}({})", format_target_type(lang_, rtd), eval_value(si.ops[2]).code);
                break;

            case kSpvOpBitcast: {
                const ExprVal src = eval_value(si.ops[2]);
                const SpirvTypeDesc std_t = resolve_type_desc(mod_, src.type_id);
                if (lang_ == ShaderTargetLanguage::Glsl460) {
                    if (rtd.scalar == SpirvScalarKind::Float && std_t.scalar == SpirvScalarKind::UInt) {
                        rhs = std::format("uintBitsToFloat({})", src.code);
                    } else if (rtd.scalar == SpirvScalarKind::Float && std_t.scalar == SpirvScalarKind::Int) {
                        rhs = std::format("intBitsToFloat({})", src.code);
                    } else if (rtd.scalar == SpirvScalarKind::UInt && std_t.scalar == SpirvScalarKind::Float) {
                        rhs = std::format("floatBitsToUint({})", src.code);
                    } else if (rtd.scalar == SpirvScalarKind::Int && std_t.scalar == SpirvScalarKind::Float) {
                        rhs = std::format("floatBitsToInt({})", src.code);
                    } else {
                        rhs = std::format("{}({})", format_glsl_type(rtd), src.code);
                    }
                } else if (lang_ == ShaderTargetLanguage::HlslSm6) {
                    if (rtd.scalar == SpirvScalarKind::Float) rhs = std::format("asfloat({})", src.code);
                    else if (rtd.scalar == SpirvScalarKind::UInt) rhs = std::format("asuint({})", src.code);
                    else if (rtd.scalar == SpirvScalarKind::Int) rhs = std::format("asint({})", src.code);
                    else rhs = std::format("{}({})", format_hlsl_type(rtd), src.code);
                } else if (lang_ == ShaderTargetLanguage::Msl23) {
                    rhs = std::format("as_type<{}>({})", format_msl_type(rtd), src.code);
                } else {
                    rhs = std::format("bitcast<{}>({})", format_wgsl_type(rtd), src.code);
                }
                break;
            }

            // Unary / binary arithmetic
            case kSpvOpSNegate:
            case kSpvOpFNegate:
                rhs = std::format("-({})", eval_value(si.ops[2]).code);
                break;
            case kSpvOpIAdd: case kSpvOpFAdd:
                rhs = std::format("({} + {})", eval_value(si.ops[2]).code, eval_value(si.ops[3]).code);
                break;
            case kSpvOpISub: case kSpvOpFSub:
                rhs = std::format("({} - {})", eval_value(si.ops[2]).code, eval_value(si.ops[3]).code);
                break;
            case kSpvOpIMul: case kSpvOpFMul:
            case kSpvOpVectorTimesScalar: case kSpvOpMatrixTimesScalar:
                rhs = std::format("({} * {})", eval_value(si.ops[2]).code, eval_value(si.ops[3]).code);
                break;
            case kSpvOpMatrixTimesVector:
            case kSpvOpVectorTimesMatrix:
            case kSpvOpMatrixTimesMatrix:
                if (lang_ == ShaderTargetLanguage::HlslSm6) {
                    rhs = std::format("mul({}, {})", eval_value(si.ops[2]).code, eval_value(si.ops[3]).code);
                } else {
                    rhs = std::format("({} * {})", eval_value(si.ops[2]).code, eval_value(si.ops[3]).code);
                }
                break;
            case kSpvOpUDiv: case kSpvOpSDiv: case kSpvOpFDiv:
                rhs = std::format("({} / {})", eval_value(si.ops[2]).code, eval_value(si.ops[3]).code);
                break;
            case kSpvOpUMod: case kSpvOpSRem: case kSpvOpSMod:
                rhs = std::format("({} % {})", eval_value(si.ops[2]).code, eval_value(si.ops[3]).code);
                break;
            case kSpvOpFRem:
            case kSpvOpFMod:
                if (lang_ == ShaderTargetLanguage::Glsl460) {
                    rhs = std::format("mod({}, {})", eval_value(si.ops[2]).code, eval_value(si.ops[3]).code);
                } else {
                    const std::string a = eval_value(si.ops[2]).code;
                    const std::string b = eval_value(si.ops[3]).code;
                    rhs = std::format("(({0}) - ({1}) * floor(({0}) / ({1})))", a, b);
                }
                break;
            case kSpvOpDot:
                rhs = std::format("dot({}, {})", eval_value(si.ops[2]).code, eval_value(si.ops[3]).code);
                break;

            // Logical & relational
            case kSpvOpAny: rhs = std::format("any({})", eval_value(si.ops[2]).code); break;
            case kSpvOpAll: rhs = std::format("all({})", eval_value(si.ops[2]).code); break;
            case kSpvOpIsNan: rhs = std::format("isnan({})", eval_value(si.ops[2]).code); break;
            case kSpvOpIsInf: rhs = std::format("isinf({})", eval_value(si.ops[2]).code); break;
            case kSpvOpLogicalEqual: rhs = std::format("({} == {})", eval_value(si.ops[2]).code, eval_value(si.ops[3]).code); break;
            case kSpvOpLogicalNotEqual: rhs = std::format("({} != {})", eval_value(si.ops[2]).code, eval_value(si.ops[3]).code); break;
            case kSpvOpLogicalOr: rhs = std::format("({} || {})", eval_value(si.ops[2]).code, eval_value(si.ops[3]).code); break;
            case kSpvOpLogicalAnd: rhs = std::format("({} && {})", eval_value(si.ops[2]).code, eval_value(si.ops[3]).code); break;
            case kSpvOpLogicalNot: rhs = std::format("!({})", eval_value(si.ops[2]).code); break;
            case kSpvOpSelect: {
                const ExprVal cond = eval_value(si.ops[2]);
                const ExprVal tval = eval_value(si.ops[3]);
                const ExprVal fval = eval_value(si.ops[4]);
                const SpirvTypeDesc ctd = resolve_type_desc(mod_, cond.type_id);
                if (lang_ == ShaderTargetLanguage::Wgsl) {
                    // WGSL select(false_val, true_val, cond)
                    rhs = std::format("select({}, {}, {})", fval.code, tval.code, cond.code);
                } else if (lang_ == ShaderTargetLanguage::Glsl460 && ctd.vector_size > 1u) {
                    // GLSL mix(false_val, true_val, bvecN_cond)
                    rhs = std::format("mix({}, {}, {})", fval.code, tval.code, cond.code);
                } else if (lang_ == ShaderTargetLanguage::Msl23 && ctd.vector_size > 1u) {
                    rhs = std::format("select({}, {}, {})", fval.code, tval.code, cond.code);
                } else {
                    rhs = std::format("({} ? {} : {})", cond.code, tval.code, fval.code);
                }
                break;
            }
            case kSpvOpIEqual: case kSpvOpFOrdEqual: case kSpvOpFUnordEqual:
                rhs = emit_cmp("==", "equal", si.ops[2], si.ops[3], rtd);
                break;
            case kSpvOpINotEqual: case kSpvOpFOrdNotEqual: case kSpvOpFUnordNotEqual:
                rhs = emit_cmp("!=", "notEqual", si.ops[2], si.ops[3], rtd);
                break;
            case kSpvOpUGreaterThan: case kSpvOpSGreaterThan:
            case kSpvOpFOrdGreaterThan: case kSpvOpFUnordGreaterThan:
                rhs = emit_cmp(">", "greaterThan", si.ops[2], si.ops[3], rtd);
                break;
            case kSpvOpUGreaterThanEqual: case kSpvOpSGreaterThanEqual:
            case kSpvOpFOrdGreaterThanEqual: case kSpvOpFUnordGreaterThanEqual:
                rhs = emit_cmp(">=", "greaterThanEqual", si.ops[2], si.ops[3], rtd);
                break;
            case kSpvOpULessThan: case kSpvOpSLessThan:
            case kSpvOpFOrdLessThan: case kSpvOpFUnordLessThan:
                rhs = emit_cmp("<", "lessThan", si.ops[2], si.ops[3], rtd);
                break;
            case kSpvOpULessThanEqual: case kSpvOpSLessThanEqual:
            case kSpvOpFOrdLessThanEqual: case kSpvOpFUnordLessThanEqual:
                rhs = emit_cmp("<=", "lessThanEqual", si.ops[2], si.ops[3], rtd);
                break;

            // Bitwise
            case kSpvOpShiftRightLogical:
            case kSpvOpShiftRightArithmetic:
                rhs = std::format("({} >> {})", eval_value(si.ops[2]).code, eval_value(si.ops[3]).code);
                break;
            case kSpvOpShiftLeftLogical:
                rhs = std::format("({} << {})", eval_value(si.ops[2]).code, eval_value(si.ops[3]).code);
                break;
            case kSpvOpBitwiseOr:
                rhs = std::format("({} | {})", eval_value(si.ops[2]).code, eval_value(si.ops[3]).code);
                break;
            case kSpvOpBitwiseXor:
                rhs = std::format("({} ^ {})", eval_value(si.ops[2]).code, eval_value(si.ops[3]).code);
                break;
            case kSpvOpBitwiseAnd:
                rhs = std::format("({} & {})", eval_value(si.ops[2]).code, eval_value(si.ops[3]).code);
                break;
            case kSpvOpNot:
                rhs = std::format("~({})", eval_value(si.ops[2]).code);
                break;
            case kSpvOpBitFieldUExtract:
            case kSpvOpBitFieldSExtract: {
                const std::string base = eval_value(si.ops[2]).code;
                const std::string off = eval_value(si.ops[3]).code;
                const std::string cnt = eval_value(si.ops[4]).code;
                if (lang_ == ShaderTargetLanguage::Glsl460) {
                    rhs = std::format("bitfieldExtract({}, {}, {})", base, off, cnt);
                } else if (lang_ == ShaderTargetLanguage::Wgsl) {
                    rhs = std::format("extractBits({}, u32({}), u32({}))", base, off, cnt);
                } else {
                    rhs = std::format("((({}) >> ({})) & ((1u << ({})) - 1u))", base, off, cnt);
                }
                break;
            }
            case kSpvOpBitFieldInsert: {
                const std::string base = eval_value(si.ops[2]).code;
                const std::string ins = eval_value(si.ops[3]).code;
                const std::string off = eval_value(si.ops[4]).code;
                const std::string cnt = eval_value(si.ops[5]).code;
                if (lang_ == ShaderTargetLanguage::Glsl460) {
                    rhs = std::format("bitfieldInsert({}, {}, {}, {})", base, ins, off, cnt);
                } else if (lang_ == ShaderTargetLanguage::Wgsl) {
                    rhs = std::format("insertBits({}, {}, u32({}), u32({}))", base, ins, off, cnt);
                } else {
                    rhs = std::format("((({}) & ~(((1u << ({})) - 1u) << ({}))) | ((({}) & ((1u << ({})) - 1u)) << ({})))",
                                      base, cnt, off, ins, cnt, off);
                }
                break;
            }

            // Derivatives
            case kSpvOpDPdx:
                rhs = std::format("{}({})", (lang_ == ShaderTargetLanguage::Glsl460) ? "dFdx" :
                                            (lang_ == ShaderTargetLanguage::HlslSm6) ? "ddx" :
                                            (lang_ == ShaderTargetLanguage::Msl23) ? "dfdx" : "dpdx",
                                  eval_value(si.ops[2]).code);
                break;
            case kSpvOpDPdy:
                rhs = std::format("{}({})", (lang_ == ShaderTargetLanguage::Glsl460) ? "dFdy" :
                                            (lang_ == ShaderTargetLanguage::HlslSm6) ? "ddy" :
                                            (lang_ == ShaderTargetLanguage::Msl23) ? "dfdy" : "dpdy",
                                  eval_value(si.ops[2]).code);
                break;
            case kSpvOpFwidth:
                rhs = std::format("{}({})", (lang_ == ShaderTargetLanguage::Wgsl) ? "fwidth" : "fwidth",
                                  eval_value(si.ops[2]).code);
                break;

            default:
                if (warned_opcodes_.insert(op).second) {
                    core::log_warn("ShaderCross", "SPIR-V opcode {} is not translated; its result becomes zero", op);
                }
                rhs = format_zero_value(lang_, rtd);
                break;
        }
        bind_ssa(res_id, res_tid, rhs, ss, indent);
    }

    struct TexelPointer {
        std::string image;
        std::string coord;
        uint32_t coord_size = 2u;
    };

    // HLSL needs no special case: Interlocked* accept a texel of a RWTexture directly.
    void emit_image_atomic(uint16_t op, const TexelPointer& texel, const std::string& val,
                           uint32_t res_id, uint32_t res_tid, std::ostringstream& ss, int indent) {
        const SpirvTypeDesc rtd = resolve_type_desc(mod_, res_tid);
        if (lang_ == ShaderTargetLanguage::Glsl460) {
            const char* fn_nm = "imageAtomicAdd";
            if (op == kSpvOpAtomicSMin || op == kSpvOpAtomicUMin) fn_nm = "imageAtomicMin";
            else if (op == kSpvOpAtomicSMax || op == kSpvOpAtomicUMax) fn_nm = "imageAtomicMax";
            else if (op == kSpvOpAtomicAnd) fn_nm = "imageAtomicAnd";
            else if (op == kSpvOpAtomicOr) fn_nm = "imageAtomicOr";
            else if (op == kSpvOpAtomicXor) fn_nm = "imageAtomicXor";
            else if (op == kSpvOpAtomicExchange) fn_nm = "imageAtomicExchange";
            const std::string operand = (op == kSpvOpAtomicISub)
                ? std::format("{}(-({}))", format_glsl_type(rtd), val) : val;
            bind_ssa(res_id, res_tid, std::format("{}({}, {}, {})", fn_nm, texel.image, texel.coord, operand), ss, indent);
            return;
        }
        // Metal 2.3 and WGSL have no image atomics. An exchange still works as a plain store when nothing
        // uses the old value; anything else cannot be expressed.
        if (op != kSpvOpAtomicExchange || used_ids_.contains(res_id) || phi_operand_ids_.contains(res_id)) {
            core::log_warn("ShaderCross", "Image atomic {} has no equivalent in this target; its result becomes zero", op);
        }
        const std::string pad(static_cast<size_t>(indent * 4), ' ');
        const bool is_int = rtd.scalar == SpirvScalarKind::Int;
        if (op == kSpvOpAtomicExchange && lang_ == ShaderTargetLanguage::Msl23) {
            ss << pad << std::format("{}.write({}4({}, 0, 0, 0), uint{}({}));\n", texel.image, is_int ? "int" : "uint", val,
                                     texel.coord_size, texel.coord);
        } else if (op == kSpvOpAtomicExchange) {
            ss << pad << std::format("textureStore({}, {}, vec4<{}>({}, 0, 0, 0));\n", texel.image, texel.coord,
                                     is_int ? "i32" : "u32", val);
        }
        bind_ssa(res_id, res_tid, format_zero_value(lang_, rtd), ss, indent);
    }

    [[nodiscard]] std::string member_name(uint32_t struct_tid, uint32_t idx) const {
        const auto it = mod_.clean_member_names.find(member_key(struct_tid, idx));
        return it != mod_.clean_member_names.end() ? it->second : std::format("m_{}", idx);
    }

    // OpCopyLogical converts between types that differ only in layout decorations. The targets see two
    // unrelated struct types, so the value is copied member by member.
    void emit_logical_copy(const std::string& dst, uint32_t dst_tid, const std::string& src, uint32_t src_tid,
                           std::ostringstream& ss, int indent, uint32_t depth) {
        const std::string pad(static_cast<size_t>(indent * 4), ' ');
        const auto dt = mod_.types.find(dst_tid);
        const auto st = mod_.types.find(src_tid);
        const bool matching = depth < 32u && dt != mod_.types.end() && st != mod_.types.end() &&
                              dt->second.opcode == st->second.opcode;
        if (matching && dt->second.opcode == kSpvOpTypeStruct && dst_tid != src_tid) {
            const size_t count = std::min(dt->second.members.size(), st->second.members.size());
            for (uint32_t i = 0u; i < static_cast<uint32_t>(count); ++i) {
                emit_logical_copy(dst + "." + member_name(dst_tid, i), dt->second.members[i],
                                  src + "." + member_name(src_tid, i), st->second.members[i], ss, indent, depth + 1u);
            }
        } else if (matching && dt->second.opcode == kSpvOpTypeArray) {
            const std::string idx = std::format("_cl{}", ++tmp_counter_);
            const uint32_t len = resolve_type_desc(mod_, dst_tid).array_size;
            if (lang_ == ShaderTargetLanguage::Wgsl) {
                ss << pad << std::format("for (var {0}: u32 = 0u; {0} < {1}u; {0}++) {{\n", idx, len);
            } else {
                ss << pad << std::format("for (uint {0} = 0u; {0} < {1}u; ++{0}) {{\n", idx, len);
            }
            const std::string sub = "[" + idx + "]";
            emit_logical_copy(dst + sub, dt->second.sub_type, src + sub, st->second.sub_type, ss, indent + 1, depth + 1u);
            ss << pad << "}\n";
        } else {
            ss << pad << dst << " = " << src << ";\n";
        }
    }

    std::string emit_cmp(const char* sym, const char* glsl_vec_fn,
                         uint32_t a_id, uint32_t b_id, const SpirvTypeDesc& rtd) {
        const std::string a = eval_value(a_id).code;
        const std::string b = eval_value(b_id).code;
        if (lang_ == ShaderTargetLanguage::Glsl460 && rtd.vector_size > 1u) {
            return std::format("{}({}, {})", glsl_vec_fn, a, b);
        }
        return std::format("({} {} {})", a, sym, b);
    }

    struct CfgContext {
        uint32_t stop_bb = 0u;
        uint32_t break_bb = 0u;
        uint32_t continue_bb = 0u;
        std::string break_flag; // Non-empty when inside a loop's inner _once wrapper
    };

    void emit_return_stmt(std::ostringstream& ss, int indent) const {
        const std::string pad(static_cast<size_t>(indent * 4), ' ');
        if (lang_ != ShaderTargetLanguage::Glsl460 &&
            (mod_.stage == ShaderStage::Vertex || mod_.stage == ShaderStage::Fragment)) {
            if (mod_.stage == ShaderStage::Fragment && output_var_ids_.size() == 1u) {
                ss << pad << "return _out." << vars_.at(output_var_ids_[0]).name << ";\n";
            } else {
                ss << pad << "return _out;\n";
            }
        } else {
            ss << pad << "return;\n";
        }
    }

    void emit_branch_to(const SpvFunction& fn,
                        uint32_t from_bb,
                        uint32_t target_bb,
                        const CfgContext& ctx,
                        std::ostringstream& ss,
                        int indent,
                        int depth) {
        const std::string pad(static_cast<size_t>(indent * 4), ' ');
        emit_edge_copies(from_bb, target_bb, ss, indent);
        if (target_bb == ctx.stop_bb) return;
        if (target_bb == ctx.break_bb && ctx.break_bb != 0u) {
            if (!ctx.break_flag.empty()) ss << pad << ctx.break_flag << " = true;\n";
            ss << pad << "break;\n";
            return;
        }
        if (target_bb == ctx.continue_bb && ctx.continue_bb != 0u) {
            if (!ctx.break_flag.empty()) {
                // Exit the inner once-loop so control flows directly into the continue block
                ss << pad << "break;\n";
            } else {
                ss << pad << "continue;\n";
            }
            return;
        }
        emit_region(fn, target_bb, ctx, ss, indent, depth + 1);
    }

    void emit_region(const SpvFunction& fn,
                     uint32_t bb_id,
                     const CfgContext& ctx,
                     std::ostringstream& ss,
                     int indent,
                     int depth) {
        if (!cfg_error_.empty() || bb_id == 0u || bb_id == ctx.stop_bb) return;
        if (depth > 96 || ++cfg_steps_ > 16384u) {
            cfg_error_ = "SPIR-V CFG exceeded structured depth/step budget (cyclic or unstructured CFG)";
            return;
        }
        auto bit = fn.block_index.find(bb_id);
        if (bit == fn.block_index.end()) {
            cfg_error_ = std::format("SPIR-V CFG references unknown basic block %{}", bb_id);
            return;
        }
        if (!active_blocks_.insert(bb_id).second) {
            cfg_error_ = std::format("Unstructured cyclic SPIR-V CFG at block %{}", bb_id);
            return;
        }
        struct ActiveBlockGuard {
            std::unordered_set<uint32_t>& set;
            uint32_t id;
            bool released = false;
            void release() noexcept {
                if (!released) {
                    set.erase(id);
                    released = true;
                }
            }
            ~ActiveBlockGuard() { release(); }
        } active_guard{active_blocks_, bb_id};

        const SpvBasicBlock& bb = fn.blocks[bit->second];
        const std::string pad(static_cast<size_t>(indent * 4), ' ');

        // Loop header (OpLoopMerge %merge %continue)
        if (bb.has_loop_merge) {
            const uint32_t l_merge = bb.loop_merge_id;
            const uint32_t l_cont = bb.loop_continue_id;
            if (l_merge == 0u || l_merge == bb_id || !fn.block_index.contains(l_merge) ||
                l_cont == 0u || !fn.block_index.contains(l_cont)) {
                cfg_error_ = std::format("Invalid SPIR-V OpLoopMerge targets at block %{} (merge=%{}, continue=%{})",
                                         bb_id, l_merge, l_cont);
                return;
            }
            const bool separate_cont = (l_cont != bb_id && l_cont != l_merge && l_cont != 0u);
            const uint32_t ltag = ++tmp_counter_;
            const std::string bflag = separate_cont ? std::format("_lbrk_{}", ltag) : "";

            if (lang_ == ShaderTargetLanguage::Wgsl) {
                ss << pad << "loop {\n";
            } else {
                ss << pad << "while (true) {\n";
            }
            for (const SpvInsn& si : bb.insns) {
                translate_insn(si, ss, indent + 1);
            }

            if (separate_cont) {
                if (lang_ == ShaderTargetLanguage::Wgsl) {
                    ss << pad << "    var " << bflag << ": bool = false;\n";
                } else {
                    ss << pad << "    bool " << bflag << " = false;\n";
                }
            }

            const auto& term = bb.terminator;
            uint32_t body_bb = 0u;
            if (term.opcode == kSpvOpBranch && !term.ops.empty()) {
                body_bb = term.ops[0];
                emit_edge_copies(bb_id, body_bb, ss, indent + 1);
            } else if (term.opcode == kSpvOpBranchConditional && term.ops.size() >= 3u) {
                const std::string cond = eval_value(term.ops[0]).code;
                const uint32_t t_bb = term.ops[1];
                const uint32_t f_bb = term.ops[2];
                if (f_bb == l_merge) {
                    ss << pad << "    if (!(" << cond << ")) {\n";
                    emit_edge_copies(bb_id, l_merge, ss, indent + 2);
                    ss << pad << "        break;\n";
                    ss << pad << "    }\n";
                    body_bb = t_bb;
                    emit_edge_copies(bb_id, body_bb, ss, indent + 1);
                } else if (t_bb == l_merge) {
                    ss << pad << "    if (" << cond << ") {\n";
                    emit_edge_copies(bb_id, l_merge, ss, indent + 2);
                    ss << pad << "        break;\n";
                    ss << pad << "    }\n";
                    body_bb = f_bb;
                    emit_edge_copies(bb_id, body_bb, ss, indent + 1);
                } else {
                    // Both branches stay inside loop; wrap with if/else inside body
                    CfgContext inner_ctx{l_cont, l_merge, l_cont, bflag};
                    if (separate_cont) {
                        if (lang_ == ShaderTargetLanguage::Wgsl) {
                            ss << pad << "    for (var _o" << ltag << ": i32 = 0; _o" << ltag << " < 1; _o" << ltag << " = 1) {\n";
                        } else {
                            ss << pad << "    for (int _o" << ltag << " = 0; _o" << ltag << " < 1; _o" << ltag << " = 1) {\n";
                        }
                    }
                    const int bi = separate_cont ? indent + 2 : indent + 1;
                    const std::string bpad(static_cast<size_t>(bi * 4), ' ');
                    ss << bpad << "if (" << cond << ") {\n";
                    emit_branch_to(fn, bb_id, t_bb, inner_ctx, ss, bi + 1, depth + 1);
                    ss << bpad << "} else {\n";
                    emit_branch_to(fn, bb_id, f_bb, inner_ctx, ss, bi + 1, depth + 1);
                    ss << bpad << "}\n";
                    if (separate_cont) {
                        ss << pad << "    }\n";
                    }
                    body_bb = 0u;
                }
            }

            if (body_bb != 0u && body_bb != l_merge && body_bb != l_cont) {
                CfgContext inner_ctx{separate_cont ? l_cont : bb_id, l_merge, l_cont, bflag};
                if (separate_cont) {
                    if (lang_ == ShaderTargetLanguage::Wgsl) {
                        ss << pad << "    for (var _o" << ltag << ": i32 = 0; _o" << ltag << " < 1; _o" << ltag << " = 1) {\n";
                    } else {
                        ss << pad << "    for (int _o" << ltag << " = 0; _o" << ltag << " < 1; _o" << ltag << " = 1) {\n";
                    }
                    emit_region(fn, body_bb, inner_ctx, ss, indent + 2, depth + 1);
                    ss << pad << "    }\n";
                } else {
                    emit_region(fn, body_bb, inner_ctx, ss, indent + 1, depth + 1);
                }
            }

            if (separate_cont) {
                ss << pad << "    if (" << bflag << ") { break; }\n";
                if (auto cit = fn.block_index.find(l_cont); cit != fn.block_index.end()) {
                    const SpvBasicBlock& cbb = fn.blocks[cit->second];
                    for (const SpvInsn& si : cbb.insns) {
                        translate_insn(si, ss, indent + 1);
                    }
                    if (cbb.terminator.opcode == kSpvOpBranch && !cbb.terminator.ops.empty()) {
                        emit_edge_copies(l_cont, cbb.terminator.ops[0], ss, indent + 1);
                    } else if (cbb.terminator.opcode == kSpvOpBranchConditional && cbb.terminator.ops.size() >= 3u) {
                        const std::string ccond = eval_value(cbb.terminator.ops[0]).code;
                        const uint32_t ct = cbb.terminator.ops[1];
                        const uint32_t cf = cbb.terminator.ops[2];
                        if (ct == l_merge) {
                            ss << pad << "    if (" << ccond << ") {\n";
                            emit_edge_copies(l_cont, l_merge, ss, indent + 2);
                            ss << pad << "        break;\n";
                            ss << pad << "    }\n";
                            emit_edge_copies(l_cont, cf, ss, indent + 1);
                        } else if (cf == l_merge) {
                            ss << pad << "    if (!(" << ccond << ")) {\n";
                            emit_edge_copies(l_cont, l_merge, ss, indent + 2);
                            ss << pad << "        break;\n";
                            ss << pad << "    }\n";
                            emit_edge_copies(l_cont, ct, ss, indent + 1);
                        } else {
                            emit_edge_copies(l_cont, bb_id, ss, indent + 1);
                        }
                    }
                }
            }
            ss << pad << "}\n";

            // Loop header exits before continuing sequentially at loop merge block
            active_guard.release();
            if (l_merge != ctx.stop_bb) {
                emit_region(fn, l_merge, ctx, ss, indent, depth + 1);
            }
            return;
        }

        // Emit block body instructions
        for (const SpvInsn& si : bb.insns) {
            translate_insn(si, ss, indent);
        }

        // Selection merge (if / else OR switch)
        const auto& term = bb.terminator;
        if (bb.has_selection_merge) {
            const uint32_t s_merge = bb.selection_merge_id;
            if (s_merge == 0u || s_merge == bb_id || !fn.block_index.contains(s_merge)) {
                cfg_error_ = std::format("Invalid SPIR-V OpSelectionMerge target at block %{} (merge=%{})",
                                         bb_id, s_merge);
                return;
            }
            if (term.opcode == kSpvOpBranchConditional && term.ops.size() >= 3u) {
                const std::string cond = eval_value(term.ops[0]).code;
                const uint32_t t_bb = term.ops[1];
                const uint32_t f_bb = term.ops[2];
                CfgContext sub_ctx = ctx;
                sub_ctx.stop_bb = s_merge;

                if (t_bb == s_merge && f_bb != s_merge) {
                    const bool has_else_phi = edge_phi_copies_.contains(member_key(bb_id, s_merge));
                    ss << pad << "if (!(" << cond << ")) {\n";
                    emit_branch_to(fn, bb_id, f_bb, sub_ctx, ss, indent + 1, depth + 1);
                    if (has_else_phi) {
                        ss << pad << "} else {\n";
                        emit_edge_copies(bb_id, s_merge, ss, indent + 1);
                    }
                    ss << pad << "}\n";
                } else if (f_bb == s_merge && t_bb != s_merge) {
                    const bool has_else_phi = edge_phi_copies_.contains(member_key(bb_id, s_merge));
                    ss << pad << "if (" << cond << ") {\n";
                    emit_branch_to(fn, bb_id, t_bb, sub_ctx, ss, indent + 1, depth + 1);
                    if (has_else_phi) {
                        ss << pad << "} else {\n";
                        emit_edge_copies(bb_id, s_merge, ss, indent + 1);
                    }
                    ss << pad << "}\n";
                } else if (t_bb != s_merge && f_bb != s_merge) {
                    ss << pad << "if (" << cond << ") {\n";
                    emit_branch_to(fn, bb_id, t_bb, sub_ctx, ss, indent + 1, depth + 1);
                    ss << pad << "} else {\n";
                    emit_branch_to(fn, bb_id, f_bb, sub_ctx, ss, indent + 1, depth + 1);
                    ss << pad << "}\n";
                } else {
                    emit_edge_copies(bb_id, s_merge, ss, indent);
                }

                active_guard.release();
                if (s_merge != ctx.stop_bb) {
                    emit_region(fn, s_merge, ctx, ss, indent, depth + 1);
                }
                return;
            }

            if (term.opcode == kSpvOpSwitch && term.ops.size() >= 2u) {
                const uint32_t def_bb = term.ops[1];
                if (term.ops.size() == 2u) {
                    // 0-case OpSwitch: glslc's structured breakable block (for early returns)
                    const uint32_t stag = ++tmp_counter_;
                    if (lang_ == ShaderTargetLanguage::Wgsl) {
                        ss << pad << "for (var _sw" << stag << ": i32 = 0; _sw" << stag << " < 1; _sw" << stag << " = 1) {\n";
                    } else {
                        ss << pad << "for (int _sw" << stag << " = 0; _sw" << stag << " < 1; _sw" << stag << " = 1) {\n";
                    }
                    CfgContext sw_ctx{s_merge, s_merge, ctx.continue_bb, ""};
                    emit_branch_to(fn, bb_id, def_bb, sw_ctx, ss, indent + 1, depth + 1);
                    ss << pad << "}\n";
                } else {
                    const ExprVal sel = eval_value(term.ops[0]);
                    const SpirvTypeDesc sel_td = resolve_type_desc(mod_, sel.type_id);
                    const bool sel_uint = (sel_td.scalar == SpirvScalarKind::UInt);
                    // Group case literals by target basic block
                    std::vector<uint32_t> case_targets;
                    std::unordered_map<uint32_t, std::vector<uint32_t>> target_lits;
                    for (size_t k = 2u; k + 1u < term.ops.size(); k += 2u) {
                        const uint32_t lit = term.ops[k];
                        const uint32_t tgt = term.ops[k + 1u];
                        if (!target_lits.contains(tgt)) case_targets.push_back(tgt);
                        target_lits[tgt].push_back(lit);
                    }
                    CfgContext sw_ctx{s_merge, s_merge, ctx.continue_bb, ""};
                    ss << pad << "switch (" << sel.code << ") {\n";
                    for (uint32_t tgt : case_targets) {
                        if (tgt == def_bb) continue;
                        if (lang_ == ShaderTargetLanguage::Wgsl) {
                            ss << pad << "    case ";
                            for (size_t li = 0u; li < target_lits[tgt].size(); ++li) {
                                if (li > 0u) ss << ", ";
                                if (sel_uint) ss << target_lits[tgt][li] << "u";
                                else ss << static_cast<int32_t>(target_lits[tgt][li]);
                            }
                            ss << ": {\n";
                            emit_branch_to(fn, bb_id, tgt, sw_ctx, ss, indent + 2, depth + 1);
                            ss << pad << "    }\n";
                        } else {
                            for (uint32_t lit : target_lits[tgt]) {
                                ss << pad << "    case ";
                                if (sel_uint) ss << lit << "u:\n";
                                else ss << static_cast<int32_t>(lit) << ":\n";
                            }
                            ss << pad << "    {\n";
                            emit_branch_to(fn, bb_id, tgt, sw_ctx, ss, indent + 2, depth + 1);
                            ss << pad << "        break;\n";
                            ss << pad << "    }\n";
                        }
                    }
                    if (lang_ == ShaderTargetLanguage::Wgsl) {
                        ss << pad << "    default: {\n";
                        if (def_bb != s_merge) emit_branch_to(fn, bb_id, def_bb, sw_ctx, ss, indent + 2, depth + 1);
                        else emit_edge_copies(bb_id, s_merge, ss, indent + 2);
                        ss << pad << "    }\n";
                    } else {
                        ss << pad << "    default: {\n";
                        if (def_bb != s_merge) emit_branch_to(fn, bb_id, def_bb, sw_ctx, ss, indent + 2, depth + 1);
                        else emit_edge_copies(bb_id, s_merge, ss, indent + 2);
                        ss << pad << "        break;\n";
                        ss << pad << "    }\n";
                    }
                    ss << pad << "}\n";
                }
                active_guard.release();
                if (s_merge != ctx.stop_bb) {
                    emit_region(fn, s_merge, ctx, ss, indent, depth + 1);
                }
                return;
            }
        }

        // Non-merge terminators
        switch (term.opcode) {
            case kSpvOpBranch:
                if (!term.ops.empty()) {
                    emit_branch_to(fn, bb_id, term.ops[0], ctx, ss, indent, depth + 1);
                }
                break;
            case kSpvOpBranchConditional:
                if (term.ops.size() >= 3u) {
                    const std::string cond = eval_value(term.ops[0]).code;
                    ss << pad << "if (" << cond << ") {\n";
                    emit_branch_to(fn, bb_id, term.ops[1], ctx, ss, indent + 1, depth + 1);
                    ss << pad << "} else {\n";
                    emit_branch_to(fn, bb_id, term.ops[2], ctx, ss, indent + 1, depth + 1);
                    ss << pad << "}\n";
                }
                break;
            case kSpvOpReturn:
            case kSpvOpReturnValue:
                emit_return_stmt(ss, indent);
                break;
            case kSpvOpKill:
            case kSpvOpTerminateInvocation:
                if (lang_ == ShaderTargetLanguage::Msl23) ss << pad << "discard_fragment();\n";
                else ss << pad << "discard;\n";
                emit_return_stmt(ss, indent);
                break;
            case kSpvOpUnreachable:
            default:
                break;
        }
    }

    void emit_function_body(const SpvFunction& fn, std::ostringstream& ss) {
        // Pre-declare _out struct for HLSL / MSL / WGSL Vertex & Fragment stages
        if (lang_ != ShaderTargetLanguage::Glsl460 &&
            (mod_.stage == ShaderStage::Vertex || mod_.stage == ShaderStage::Fragment)) {
            const char* out_ty = (mod_.stage == ShaderStage::Vertex)
                ? (lang_ == ShaderTargetLanguage::HlslSm6 ? "VSOutput" : "VertexOut")
                : (lang_ == ShaderTargetLanguage::HlslSm6 ? "PSOutput" : "FragmentOut");
            if (lang_ == ShaderTargetLanguage::HlslSm6) {
                ss << "    " << out_ty << " _out = (" << out_ty << ")0;\n";
            } else if (lang_ == ShaderTargetLanguage::Msl23) {
                ss << "    " << out_ty << " _out{};\n";
            } else {
                ss << "    var _out: " << out_ty << ";\n";
            }
        }
        if (used_builtins_.contains(kBiPointSize) && lang_ != ShaderTargetLanguage::Glsl460) {
            if (lang_ == ShaderTargetLanguage::Wgsl) ss << "    var _builtin_point_size: f32 = 1.0;\n";
            else ss << "    float _builtin_point_size = 1.0;\n";
        }

        // Declare Function-scope local OpVariables
        for (const SpvVarInfo& lv : fn.local_vars) {
            const uint32_t pt = pointee_of_ptr(lv.ptr_type_id);
            const SpirvTypeDesc td = resolve_type_desc(mod_, pt);
            const std::string raw = mod_.names.contains(lv.result_id) ? mod_.names.at(lv.result_id) : "";
            const std::string nm = make_unique_ident(
                sanitize_ident(raw, std::format("loc_{}", lv.result_id)), 0u, 0u, lv.result_id, used_names_);
            VarMeta vm{};
            vm.var_id = lv.result_id;
            vm.pointee_type_id = pt;
            vm.kind = VarKind::Local;
            vm.name = nm;
            vars_[lv.result_id] = vm;
            ss << "    " << format_target_var_decl(lang_, td, nm) << ";\n";
        }

        // Pre-declare OpPhi variables in sorted ID order
        std::vector<uint32_t> sorted_phis;
        sorted_phis.reserve(phi_vars_.size());
        for (const auto& [pid, _] : phi_vars_) sorted_phis.push_back(pid);
        std::sort(sorted_phis.begin(), sorted_phis.end());
        for (uint32_t pid : sorted_phis) {
            const SpirvTypeDesc td = resolve_type_desc(mod_, phi_vars_[pid]);
            ss << "    " << format_target_var_decl(lang_, td, std::format("phi_{}", pid)) << ";\n";
        }

        // Pre-declare cross-block SSA variables in sorted ID order
        std::vector<uint32_t> sorted_ssa;
        sorted_ssa.reserve(cross_block_ssa_.size());
        for (const auto& [sid, _] : cross_block_ssa_) sorted_ssa.push_back(sid);
        std::sort(sorted_ssa.begin(), sorted_ssa.end());
        for (uint32_t sid : sorted_ssa) {
            const SpirvTypeDesc td = resolve_type_desc(mod_, cross_block_ssa_[sid]);
            ss << "    " << format_target_var_decl(lang_, td, std::format("v_{}", sid)) << ";\n";
        }

        CfgContext root_ctx{};
        emit_region(fn, fn.blocks[0].label_id, root_ctx, ss, 1, 0);
    }

    void emit_helpers(std::ostringstream& ss) const {
        if (lang_ == ShaderTargetLanguage::Glsl460) return;

        if (lang_ == ShaderTargetLanguage::HlslSm6) {
            if (need_helper_unpack_snorm_) {
                ss << "float2 stratum_unpack_snorm2x16(uint p) {\n"
                   << "    int lo = int(p << 16u) >> 16;\n"
                   << "    int hi = int(p) >> 16;\n"
                   << "    return clamp(float2(lo, hi) / 32767.0, -1.0, 1.0);\n"
                   << "}\n";
            }
            if (need_helper_pack_snorm_) {
                ss << "uint stratum_pack_snorm2x16(float2 v) {\n"
                   << "    int2 q = int2(round(clamp(v, -1.0, 1.0) * 32767.0));\n"
                   << "    return (uint(q.x) & 0xFFFFu) | ((uint(q.y) & 0xFFFFu) << 16u);\n"
                   << "}\n";
            }
            if (need_helper_unpack_half_) {
                ss << "float2 stratum_unpack_half2x16(uint p) {\n"
                   << "    return float2(f16tof32(p & 0xFFFFu), f16tof32(p >> 16u));\n"
                   << "}\n";
            }
            if (need_helper_unpack_unorm4_) {
                ss << "float4 stratum_unpack_unorm4x8(uint p) {\n"
                   << "    return float4(p & 0xFFu, (p >> 8u) & 0xFFu, (p >> 16u) & 0xFFu, (p >> 24u) & 0xFFu) / 255.0;\n"
                   << "}\n";
            }
            if (need_helper_inv3_) {
                ss << "float3x3 stratum_inverse3(float3x3 m) {\n"
                   << "    float c00 = m[1][1]*m[2][2] - m[1][2]*m[2][1];\n"
                   << "    float c01 = m[1][2]*m[2][0] - m[1][0]*m[2][2];\n"
                   << "    float c02 = m[1][0]*m[2][1] - m[1][1]*m[2][0];\n"
                   << "    float det = m[0][0]*c00 + m[0][1]*c01 + m[0][2]*c02;\n"
                   << "    float inv_d = (abs(det) > 1e-8) ? (1.0 / det) : 0.0;\n"
                   << "    float3x3 adj;\n"
                   << "    adj[0][0] = c00; adj[1][0] = c01; adj[2][0] = c02;\n"
                   << "    adj[0][1] = m[0][2]*m[2][1] - m[0][1]*m[2][2];\n"
                   << "    adj[1][1] = m[0][0]*m[2][2] - m[0][2]*m[2][0];\n"
                   << "    adj[2][1] = m[0][1]*m[2][0] - m[0][0]*m[2][1];\n"
                   << "    adj[0][2] = m[0][1]*m[1][2] - m[0][2]*m[1][1];\n"
                   << "    adj[1][2] = m[0][2]*m[1][0] - m[0][0]*m[1][2];\n"
                   << "    adj[2][2] = m[0][0]*m[1][1] - m[0][1]*m[1][0];\n"
                   << "    return adj * inv_d;\n"
                   << "}\n";
            }
            if (need_helper_inv4_) {
                ss << "float4x4 stratum_inverse4(float4x4 m) {\n"
                   << "    float s0 = m[0][0]*m[1][1] - m[1][0]*m[0][1];\n"
                   << "    float s1 = m[0][0]*m[1][2] - m[1][0]*m[0][2];\n"
                   << "    float s2 = m[0][0]*m[1][3] - m[1][0]*m[0][3];\n"
                   << "    float s3 = m[0][1]*m[1][2] - m[1][1]*m[0][2];\n"
                   << "    float s4 = m[0][1]*m[1][3] - m[1][1]*m[0][3];\n"
                   << "    float s5 = m[0][2]*m[1][3] - m[1][2]*m[0][3];\n"
                   << "    float c5 = m[2][2]*m[3][3] - m[3][2]*m[2][3];\n"
                   << "    float c4 = m[2][1]*m[3][3] - m[3][1]*m[2][3];\n"
                   << "    float c3 = m[2][1]*m[3][2] - m[3][1]*m[2][2];\n"
                   << "    float c2 = m[2][0]*m[3][3] - m[3][0]*m[2][3];\n"
                   << "    float c1 = m[2][0]*m[3][2] - m[3][0]*m[2][2];\n"
                   << "    float c0 = m[2][0]*m[3][1] - m[3][0]*m[2][1];\n"
                   << "    float det = s0*c5 - s1*c4 + s2*c3 + s3*c2 - s4*c1 + s5*c0;\n"
                   << "    if (abs(det) <= 1e-8) return m;\n"
                   << "    float inv_d = 1.0 / det;\n"
                   << "    float4x4 inv;\n"
                   << "    inv[0][0] = ( m[1][1]*c5 - m[1][2]*c4 + m[1][3]*c3) * inv_d;\n"
                   << "    inv[0][1] = (-m[0][1]*c5 + m[0][2]*c4 - m[0][3]*c3) * inv_d;\n"
                   << "    inv[0][2] = ( m[3][1]*s5 - m[3][2]*s4 + m[3][3]*s3) * inv_d;\n"
                   << "    inv[0][3] = (-m[2][1]*s5 + m[2][2]*s4 - m[2][3]*s3) * inv_d;\n"
                   << "    inv[1][0] = (-m[1][0]*c5 + m[1][2]*c2 - m[1][3]*c1) * inv_d;\n"
                   << "    inv[1][1] = ( m[0][0]*c5 - m[0][2]*c2 + m[0][3]*c1) * inv_d;\n"
                   << "    inv[1][2] = (-m[3][0]*s5 + m[3][2]*s2 - m[3][3]*s1) * inv_d;\n"
                   << "    inv[1][3] = ( m[2][0]*s5 - m[2][2]*s2 + m[2][3]*s1) * inv_d;\n"
                   << "    inv[2][0] = ( m[1][0]*c4 - m[1][1]*c2 + m[1][3]*c0) * inv_d;\n"
                   << "    inv[2][1] = (-m[0][0]*c4 + m[0][1]*c2 - m[0][3]*c0) * inv_d;\n"
                   << "    inv[2][2] = ( m[3][0]*s4 - m[3][1]*s2 + m[3][3]*s0) * inv_d;\n"
                   << "    inv[2][3] = (-m[2][0]*s4 + m[2][1]*s2 - m[2][3]*s0) * inv_d;\n"
                   << "    inv[3][0] = (-m[1][0]*c3 + m[1][1]*c1 - m[1][2]*c0) * inv_d;\n"
                   << "    inv[3][1] = ( m[0][0]*c3 - m[0][1]*c1 + m[0][2]*c0) * inv_d;\n"
                   << "    inv[3][2] = (-m[3][0]*s3 + m[3][1]*s1 - m[3][2]*s0) * inv_d;\n"
                   << "    inv[3][3] = ( m[2][0]*s3 - m[2][1]*s1 + m[2][2]*s0) * inv_d;\n"
                   << "    return inv;\n"
                   << "}\n";
            }
        } else if (lang_ == ShaderTargetLanguage::Msl23) {
            if (need_helper_unpack_snorm_) {
                ss << "inline float2 stratum_unpack_snorm2x16(uint p) {\n"
                   << "    return unpack_snorm2x16_to_float(p);\n"
                   << "}\n";
            }
            if (need_helper_pack_snorm_) {
                ss << "inline uint stratum_pack_snorm2x16(float2 v) {\n"
                   << "    return pack_float_to_snorm2x16(v);\n"
                   << "}\n";
            }
            if (need_helper_unpack_half_) {
                ss << "inline float2 stratum_unpack_half2x16(uint p) {\n"
                   << "    return float2(as_type<half2>(p));\n"
                   << "}\n";
            }
            if (need_helper_unpack_unorm4_) {
                ss << "inline float4 stratum_unpack_unorm4x8(uint p) {\n"
                   << "    return unpack_unorm4x8_to_float(p);\n"
                   << "}\n";
            }
            if (need_helper_inv3_) {
                ss << "inline float3x3 stratum_inverse3(float3x3 m) {\n"
                   << "    float3 c0 = cross(m[1], m[2]);\n"
                   << "    float3 c1 = cross(m[2], m[0]);\n"
                   << "    float3 c2 = cross(m[0], m[1]);\n"
                   << "    float det = dot(m[0], c0);\n"
                   << "    float inv_d = (abs(det) > 1e-8f) ? (1.0f / det) : 0.0f;\n"
                   << "    return transpose(float3x3(c0, c1, c2)) * inv_d;\n"
                   << "}\n";
            }
            if (need_helper_inv4_) {
                ss << "inline float4x4 stratum_inverse4(float4x4 m) {\n"
                   << "    float s0 = m[0][0]*m[1][1] - m[1][0]*m[0][1];\n"
                   << "    float s1 = m[0][0]*m[1][2] - m[1][0]*m[0][2];\n"
                   << "    float s2 = m[0][0]*m[1][3] - m[1][0]*m[0][3];\n"
                   << "    float s3 = m[0][1]*m[1][2] - m[1][1]*m[0][2];\n"
                   << "    float s4 = m[0][1]*m[1][3] - m[1][1]*m[0][3];\n"
                   << "    float s5 = m[0][2]*m[1][3] - m[1][2]*m[0][3];\n"
                   << "    float c5 = m[2][2]*m[3][3] - m[3][2]*m[2][3];\n"
                   << "    float c4 = m[2][1]*m[3][3] - m[3][1]*m[2][3];\n"
                   << "    float c3 = m[2][1]*m[3][2] - m[3][1]*m[2][2];\n"
                   << "    float c2 = m[2][0]*m[3][3] - m[3][0]*m[2][3];\n"
                   << "    float c1 = m[2][0]*m[3][2] - m[3][0]*m[2][2];\n"
                   << "    float c0 = m[2][0]*m[3][1] - m[3][0]*m[2][1];\n"
                   << "    float det = s0*c5 - s1*c4 + s2*c3 + s3*c2 - s4*c1 + s5*c0;\n"
                   << "    if (abs(det) <= 1e-8f) return m;\n"
                   << "    float inv_d = 1.0f / det;\n"
                   << "    float4x4 inv;\n"
                   << "    inv[0][0] = ( m[1][1]*c5 - m[1][2]*c4 + m[1][3]*c3) * inv_d;\n"
                   << "    inv[0][1] = (-m[0][1]*c5 + m[0][2]*c4 - m[0][3]*c3) * inv_d;\n"
                   << "    inv[0][2] = ( m[3][1]*s5 - m[3][2]*s4 + m[3][3]*s3) * inv_d;\n"
                   << "    inv[0][3] = (-m[2][1]*s5 + m[2][2]*s4 - m[2][3]*s3) * inv_d;\n"
                   << "    inv[1][0] = (-m[1][0]*c5 + m[1][2]*c2 - m[1][3]*c1) * inv_d;\n"
                   << "    inv[1][1] = ( m[0][0]*c5 - m[0][2]*c2 + m[0][3]*c1) * inv_d;\n"
                   << "    inv[1][2] = (-m[3][0]*s5 + m[3][2]*s2 - m[3][3]*s1) * inv_d;\n"
                   << "    inv[1][3] = ( m[2][0]*s5 - m[2][2]*s2 + m[2][3]*s1) * inv_d;\n"
                   << "    inv[2][0] = ( m[1][0]*c4 - m[1][1]*c2 + m[1][3]*c0) * inv_d;\n"
                   << "    inv[2][1] = (-m[0][0]*c4 + m[0][1]*c2 - m[0][3]*c0) * inv_d;\n"
                   << "    inv[2][2] = ( m[3][0]*s4 - m[3][1]*s2 + m[3][3]*s0) * inv_d;\n"
                   << "    inv[2][3] = (-m[2][0]*s4 + m[2][1]*s2 - m[2][3]*s0) * inv_d;\n"
                   << "    inv[3][0] = (-m[1][0]*c3 + m[1][1]*c1 - m[1][2]*c0) * inv_d;\n"
                   << "    inv[3][1] = ( m[0][0]*c3 - m[0][1]*c1 + m[0][2]*c0) * inv_d;\n"
                   << "    inv[3][2] = (-m[3][0]*s3 + m[3][1]*s1 - m[3][2]*s0) * inv_d;\n"
                   << "    inv[3][3] = ( m[2][0]*s3 - m[2][1]*s1 + m[2][2]*s0) * inv_d;\n"
                   << "    return inv;\n"
                   << "}\n";
            }
        } else if (lang_ == ShaderTargetLanguage::Wgsl) {
            if (need_helper_inv3_) {
                ss << "fn stratum_inverse3(m: mat3x3<f32>) -> mat3x3<f32> {\n"
                   << "    let c0 = cross(m[1], m[2]);\n"
                   << "    let c1 = cross(m[2], m[0]);\n"
                   << "    let c2 = cross(m[0], m[1]);\n"
                   << "    let det = dot(m[0], c0);\n"
                   << "    let inv_d = select(0.0, 1.0 / det, abs(det) > 1e-8);\n"
                   << "    return transpose(mat3x3<f32>(c0, c1, c2)) * inv_d;\n"
                   << "}\n";
            }
            if (need_helper_inv4_) {
                ss << "fn stratum_inverse4(m: mat4x4<f32>) -> mat4x4<f32> {\n"
                   << "    let s0 = m[0][0]*m[1][1] - m[1][0]*m[0][1];\n"
                   << "    let s1 = m[0][0]*m[1][2] - m[1][0]*m[0][2];\n"
                   << "    let s2 = m[0][0]*m[1][3] - m[1][0]*m[0][3];\n"
                   << "    let s3 = m[0][1]*m[1][2] - m[1][1]*m[0][2];\n"
                   << "    let s4 = m[0][1]*m[1][3] - m[1][1]*m[0][3];\n"
                   << "    let s5 = m[0][2]*m[1][3] - m[1][2]*m[0][3];\n"
                   << "    let c5 = m[2][2]*m[3][3] - m[3][2]*m[2][3];\n"
                   << "    let c4 = m[2][1]*m[3][3] - m[3][1]*m[2][3];\n"
                   << "    let c3 = m[2][1]*m[3][2] - m[3][1]*m[2][2];\n"
                   << "    let c2 = m[2][0]*m[3][3] - m[3][0]*m[2][3];\n"
                   << "    let c1 = m[2][0]*m[3][2] - m[3][0]*m[2][2];\n"
                   << "    let c0 = m[2][0]*m[3][1] - m[3][0]*m[2][1];\n"
                   << "    let det = s0*c5 - s1*c4 + s2*c3 + s3*c2 - s4*c1 + s5*c0;\n"
                   << "    if (abs(det) <= 1e-8) { return m; }\n"
                   << "    let inv_d = 1.0 / det;\n"
                   << "    return mat4x4<f32>(\n"
                   << "        vec4<f32>(( m[1][1]*c5 - m[1][2]*c4 + m[1][3]*c3) * inv_d, (-m[0][1]*c5 + m[0][2]*c4 - m[0][3]*c3) * inv_d, ( m[3][1]*s5 - m[3][2]*s4 + m[3][3]*s3) * inv_d, (-m[2][1]*s5 + m[2][2]*s4 - m[2][3]*s3) * inv_d),\n"
                   << "        vec4<f32>((-m[1][0]*c5 + m[1][2]*c2 - m[1][3]*c1) * inv_d, ( m[0][0]*c5 - m[0][2]*c2 + m[0][3]*c1) * inv_d, (-m[3][0]*s5 + m[3][2]*s2 - m[3][3]*s1) * inv_d, ( m[2][0]*s5 - m[2][2]*s2 + m[2][3]*s1) * inv_d),\n"
                   << "        vec4<f32>(( m[1][0]*c4 - m[1][1]*c2 + m[1][3]*c0) * inv_d, (-m[0][0]*c4 + m[0][1]*c2 - m[0][3]*c0) * inv_d, ( m[3][0]*s4 - m[3][1]*s2 + m[3][3]*s0) * inv_d, (-m[2][0]*s4 + m[2][1]*s2 - m[2][3]*s0) * inv_d),\n"
                   << "        vec4<f32>((-m[1][0]*c3 + m[1][1]*c1 - m[1][2]*c0) * inv_d, ( m[0][0]*c3 - m[0][1]*c1 + m[0][2]*c0) * inv_d, (-m[3][0]*s3 + m[3][1]*s1 - m[3][2]*s0) * inv_d, ( m[2][0]*s3 - m[2][1]*s1 + m[2][2]*s0) * inv_d)\n"
                   << "    );\n"
                   << "}\n";
            }
        }
        if (need_helper_unpack_snorm_ || need_helper_pack_snorm_ || need_helper_unpack_half_ ||
            need_helper_unpack_unorm4_ || need_helper_inv3_ || need_helper_inv4_) {
            ss << "\n";
        }
    }

    void emit_module_header_and_decls(std::ostringstream& ss, const SpvFunction& /*entry*/) {
        if (lang_ == ShaderTargetLanguage::Glsl460) {
            ss << "#version 460 core\n";
            ss << "// Decompiled from SPIR-V " << mod_.version_major << "." << mod_.version_minor
               << " (" << to_string(mod_.stage) << ")\n\n";
            if (mod_.stage == ShaderStage::Compute) {
                ss << "layout(local_size_x = " << mod_.local_size[0]
                   << ", local_size_y = " << mod_.local_size[1]
                   << ", local_size_z = " << mod_.local_size[2] << ") in;\n\n";
            }
            emit_struct_defs(ss, lang_, refl_.struct_defs);
            emit_glsl_io_and_resources(ss);
            ss << "\nvoid main() {\n";
        } else if (lang_ == ShaderTargetLanguage::HlslSm6) {
            ss << "// Decompiled HLSL SM 6.0 (Direct3D 12) from SPIR-V "
               << mod_.version_major << "." << mod_.version_minor << " (" << to_string(mod_.stage) << ")\n\n";
            emit_helpers(ss);
            emit_struct_defs(ss, lang_, refl_.struct_defs);
            emit_hlsl_resources_and_sig(ss);
        } else if (lang_ == ShaderTargetLanguage::Msl23) {
            ss << "#include <metal_stdlib>\nusing namespace metal;\n\n";
            ss << "// Decompiled MSL 2.3 (Apple Metal) from SPIR-V "
               << mod_.version_major << "." << mod_.version_minor << " (" << to_string(mod_.stage) << ")\n\n";
            emit_helpers(ss);
            emit_struct_defs(ss, lang_, refl_.struct_defs);
            emit_msl_resources_and_sig(ss);
        } else {
            ss << "// Decompiled WGSL (WebGPU) from SPIR-V "
               << mod_.version_major << "." << mod_.version_minor << " (" << to_string(mod_.stage) << ")\n\n";
            emit_helpers(ss);
            emit_struct_defs(ss, lang_, refl_.struct_defs);
            emit_wgsl_resources_and_sig(ss);
        }
    }

    void emit_entry_epilogue(std::ostringstream& ss) const {
        ss << "}\n";
    }

    void emit_struct_block_members(std::ostringstream& ss, uint32_t struct_id, ShaderTargetLanguage lang,
                                   bool allow_runtime_array, const std::string& hlsl_prefix = "") const {
        auto it = mod_.types.find(struct_id);
        if (it == mod_.types.end() || it->second.opcode != kSpvOpTypeStruct || it->second.members.empty()) {
            if (lang == ShaderTargetLanguage::Wgsl) ss << "    raw_data: array<vec4<f32>, 4>,\n";
            else ss << "    " << (lang == ShaderTargetLanguage::Glsl460 ? "vec4" : "float4") << " raw_data[4];\n";
            return;
        }
        const auto& members = it->second.members;
        for (uint32_t mi = 0u; mi < static_cast<uint32_t>(members.size()); ++mi) {
            const SpirvTypeDesc td = resolve_type_desc(mod_, members[mi]);
            const std::string mn = mod_.clean_member_names.contains(member_key(struct_id, mi))
                ? mod_.clean_member_names.at(member_key(struct_id, mi))
                : std::format("m_{}", mi);
            if (lang == ShaderTargetLanguage::Wgsl) {
                std::string elem_ty = format_wgsl_type(td);
                if (atomic_member_keys_.contains(member_key(struct_id, mi)) &&
                    td.vector_size == 1u && td.matrix_cols == 1u &&
                    (td.scalar == SpirvScalarKind::UInt || td.scalar == SpirvScalarKind::Int)) {
                    elem_ty = (td.scalar == SpirvScalarKind::Int) ? "atomic<i32>" : "atomic<u32>";
                }
                if (td.array_size == 0u) ss << "    " << mn << ": array<" << elem_ty << ">,\n";
                else if (td.array_size > 1u) ss << "    " << mn << ": array<" << elem_ty << ", " << td.array_size << ">,\n";
                else ss << "    " << mn << ": " << elem_ty << ",\n";
            } else {
                ss << "    " << format_target_type(lang, td) << " " << hlsl_prefix << mn;
                if (td.array_size == 0u) {
                    if (allow_runtime_array && lang == ShaderTargetLanguage::Glsl460 && mi + 1u == members.size()) ss << "[]";
                    else ss << "[1]";
                } else if (td.array_size > 1u) {
                    ss << "[" << td.array_size << "]";
                }
                ss << ";\n";
            }
        }
    }

    void emit_glsl_io_and_resources(std::ostringstream& ss) {
        for (uint32_t vid : input_var_ids_) {
            const VarMeta& m = vars_.at(vid);
            const SpirvTypeDesc td = resolve_type_desc(mod_, m.pointee_type_id);
            const bool need_flat = m.is_flat ||
                (mod_.stage == ShaderStage::Fragment &&
                 (td.scalar == SpirvScalarKind::Int || td.scalar == SpirvScalarKind::UInt));
            ss << "layout(location = " << m.location << ") " << (need_flat ? "flat " : "")
               << "in " << format_glsl_type(td) << " " << m.name;
            if (td.array_size > 1u) ss << "[" << td.array_size << "]";
            ss << ";\n";
        }
        if (!input_var_ids_.empty()) ss << "\n";

        for (uint32_t vid : output_var_ids_) {
            const VarMeta& m = vars_.at(vid);
            const SpirvTypeDesc td = resolve_type_desc(mod_, m.pointee_type_id);
            const bool need_flat = m.is_flat ||
                (mod_.stage == ShaderStage::Vertex &&
                 (td.scalar == SpirvScalarKind::Int || td.scalar == SpirvScalarKind::UInt));
            ss << "layout(location = " << m.location << ") " << (need_flat ? "flat " : "")
               << "out " << format_glsl_type(td) << " " << m.name;
            if (td.array_size > 1u) ss << "[" << td.array_size << "]";
            ss << ";\n";
        }
        if (!output_var_ids_.empty()) ss << "\n";

        for (uint32_t vid : extra_global_var_ids_) {
            const VarMeta& m = vars_.at(vid);
            const SpirvTypeDesc td = resolve_type_desc(mod_, m.pointee_type_id);
            if (m.kind == VarKind::WorkgroupGlobal) ss << "shared ";
            ss << format_glsl_type(td) << " " << m.name;
            if (td.array_size > 1u) ss << "[" << td.array_size << "]";
            ss << ";\n";
        }

        uint32_t next_ubo = 0u, next_ssbo = 0u, next_tex = 0u, next_img = 0u;
        if (push_const_var_id_ != 0u) {
            const VarMeta& pc = vars_.at(push_const_var_id_);
            ss << "layout(std140, binding = " << opts_.gl_push_constant_slot << ") uniform PushConstantsBlock {\n";
            emit_struct_block_members(ss, pc.pointee_type_id, lang_, false);
            ss << "} " << pc.name << ";\n\n";
        }

        for (size_t bi = 0u; bi < binding_var_ids_.size(); ++bi) {
            const VarMeta& m = vars_.at(binding_var_ids_[bi]);
            const std::string btype = std::format("Blk_{}_{}_{}", m.set, m.binding, bi);
            TargetBindingSlot slot{};
            slot.name = m.name;
            slot.vk_set = m.set;
            slot.vk_binding = m.binding;

            if (m.kind == VarKind::UniformBuffer) {
                if (push_const_var_id_ != 0u && next_ubo == opts_.gl_push_constant_slot) ++next_ubo;
                slot.kind = SpirvResourceKind::UniformBuffer;
                slot.target_index = next_ubo++;
                slot.hlsl_register_kind = 'b';
                ss << "layout(std140, binding = " << slot.target_index << ") uniform " << btype << " {\n";
                emit_struct_block_members(ss, m.pointee_type_id, lang_, false);
                ss << "} " << m.name << ";\n\n";
            } else if (m.kind == VarKind::StorageBuffer) {
                slot.kind = SpirvResourceKind::StorageBuffer;
                slot.target_index = next_ssbo++;
                slot.hlsl_register_kind = m.readonly ? 't' : 'u';
                ss << "layout(std430, binding = " << slot.target_index << ") "
                   << (m.readonly ? "readonly " : (m.writeonly ? "writeonly " : ""))
                   << "buffer " << btype << " {\n";
                emit_struct_block_members(ss, m.pointee_type_id, lang_, true);
                ss << "} " << m.name << ";\n\n";
            } else if (m.kind == VarKind::CombinedSampler || m.kind == VarKind::SampledImage) {
                slot.kind = (m.kind == VarKind::CombinedSampler) ? SpirvResourceKind::CombinedImageSampler : SpirvResourceKind::SampledImage;
                SpirvResourceBinding tmp_rb{};
                tmp_rb.image_dim = m.image_dim;
                tmp_rb.image_arrayed = m.image_arrayed;
                tmp_rb.image_scalar = m.image_scalar;
                const uint32_t arr_len = (m.array_cap > 0u) ? m.array_cap : 1u;
                slot.target_index = next_tex;
                next_tex += arr_len;
                slot.hlsl_register_kind = 't';
                ss << "layout(binding = " << slot.target_index << ") uniform " << glsl_sampler_type(tmp_rb) << " " << m.name;
                if (m.array_cap > 0u) ss << "[" << arr_len << "]";
                ss << ";\n";
            } else if (m.kind == VarKind::StorageImage) {
                slot.kind = SpirvResourceKind::StorageImage;
                SpirvResourceBinding tmp_rb{};
                tmp_rb.image_dim = m.image_dim;
                tmp_rb.image_arrayed = m.image_arrayed;
                tmp_rb.image_scalar = m.image_scalar;
                const GlslImageFormatMeta fmeta = resolve_spv_image_format(m.image_format, m.image_scalar);
                const uint32_t arr_len = (m.array_cap > 0u) ? m.array_cap : 1u;
                slot.target_index = next_img;
                next_img += arr_len;
                slot.hlsl_register_kind = 'u';
                ss << "layout(binding = " << slot.target_index;
                if (fmeta.qualifier[0] != '\0') ss << ", " << fmeta.qualifier;
                else if (!m.readonly) {
                    if (fmeta.scalar_kind == SpirvScalarKind::UInt) ss << ", rgba32ui";
                    else if (fmeta.scalar_kind == SpirvScalarKind::Int) ss << ", rgba32i";
                    else ss << ", rgba16f";
                }
                ss << ") " << (m.readonly ? "readonly " : (m.writeonly ? "writeonly " : ""))
                   << "uniform " << glsl_storage_image_type(tmp_rb, fmeta.scalar_kind) << " " << m.name;
                if (m.array_cap > 0u) ss << "[" << arr_len << "]";
                ss << ";\n";
            }
            out_map_.push_back(slot);
        }
    }

    void emit_hlsl_resources_and_sig(std::ostringstream& ss) {
        uint32_t next_b = 0u, next_t = 0u, next_u = 0u, next_s = 0u;
        if (push_const_var_id_ != 0u) {
            const VarMeta& pc = vars_.at(push_const_var_id_);
            ss << "cbuffer PushConstants : register(b0, space15) {\n";
            emit_struct_block_members(ss, pc.pointee_type_id, lang_, false, "pc_");
            ss << "};\n\n";
        }

        for (uint32_t vid : extra_global_var_ids_) {
            const VarMeta& m = vars_.at(vid);
            const SpirvTypeDesc td = resolve_type_desc(mod_, m.pointee_type_id);
            if (m.kind == VarKind::WorkgroupGlobal) ss << "groupshared ";
            else ss << "static ";
            ss << format_hlsl_type(td) << " " << m.name;
            if (td.array_size > 1u) ss << "[" << td.array_size << "]";
            ss << ";\n";
        }

        for (size_t bi = 0u; bi < binding_var_ids_.size(); ++bi) {
            const VarMeta& m = vars_.at(binding_var_ids_[bi]);
            TargetBindingSlot slot{};
            slot.name = m.name;
            slot.vk_set = m.set;
            slot.vk_binding = m.binding;
            slot.target_space = m.set;

            if (m.kind == VarKind::UniformBuffer) {
                slot.kind = SpirvResourceKind::UniformBuffer;
                slot.target_index = next_b++;
                slot.hlsl_register_kind = 'b';
                ss << "cbuffer " << m.name << "_cb : register(b" << slot.target_index << ", space" << m.set << ") {\n";
                emit_struct_block_members(ss, m.pointee_type_id, lang_, false, m.name + "_");
                ss << "};\n\n";
            } else if (m.kind == VarKind::StorageBuffer) {
                slot.kind = SpirvResourceKind::StorageBuffer;
                std::string elem_t = "float4";
                auto tit = mod_.types.find(m.pointee_type_id);
                if (tit != mod_.types.end() && tit->second.opcode == kSpvOpTypeStruct && !tit->second.members.empty()) {
                    if (m.hlsl_ssbo_mode == 1u) {
                        const uint32_t rarr_tid = tit->second.members[0];
                        const uint32_t el_tid = mod_.types.at(rarr_tid).sub_type;
                        elem_t = format_hlsl_type(resolve_type_desc(mod_, el_tid));
                    } else if (tit->second.members.size() == 1u) {
                        elem_t = format_hlsl_type(resolve_type_desc(mod_, tit->second.members[0]));
                    } else {
                        elem_t = std::format("HlslBlk_{}_{}", m.set, m.binding);
                        ss << "struct " << elem_t << " {\n";
                        emit_struct_block_members(ss, m.pointee_type_id, lang_, false);
                        ss << "};\n";
                    }
                }
                if (m.readonly) {
                    slot.target_index = next_t++;
                    slot.hlsl_register_kind = 't';
                    ss << "StructuredBuffer<" << elem_t << "> " << m.name
                       << " : register(t" << slot.target_index << ", space" << m.set << ");\n";
                } else {
                    slot.target_index = next_u++;
                    slot.hlsl_register_kind = 'u';
                    ss << "RWStructuredBuffer<" << elem_t << "> " << m.name
                       << " : register(u" << slot.target_index << ", space" << m.set << ");\n";
                }
            } else if (m.kind == VarKind::CombinedSampler || m.kind == VarKind::SampledImage) {
                slot.kind = (m.kind == VarKind::CombinedSampler) ? SpirvResourceKind::CombinedImageSampler : SpirvResourceKind::SampledImage;
                const char* tex_t = "Texture2D<float4>";
                if (m.image_dim == SpirvImageDim::Dim3D) tex_t = "Texture3D<float4>";
                else if (m.image_dim == SpirvImageDim::Cube) tex_t = "TextureCube<float4>";
                else if (m.image_arrayed) tex_t = "Texture2DArray<float4>";
                const SpirvTypeDesc ptd = resolve_type_desc(mod_, m.pointee_type_id);
                slot.target_index = next_t++;
                slot.hlsl_register_kind = 't';
                ss << tex_t << " " << m.name;
                if (ptd.array_size == 0u) ss << "[]";
                else if (ptd.array_size > 1u) ss << "[" << ptd.array_size << "]";
                ss << " : register(t" << slot.target_index << ", space" << m.set << ");\n";
                if (m.kind == VarKind::CombinedSampler) {
                    const uint32_t sreg = next_s++;
                    ss << "SamplerState " << m.sampler_name;
                    if (ptd.array_size == 0u) ss << "[]";
                    else if (ptd.array_size > 1u) ss << "[" << ptd.array_size << "]";
                    ss << " : register(s" << sreg << ", space" << m.set << ");\n";
                }
            } else if (m.kind == VarKind::StorageImage) {
                slot.kind = SpirvResourceKind::StorageImage;
                std::string texel_type = "float4";
                if (atomic_image_vars_.contains(binding_var_ids_[bi])) {  // Interlocked* need a scalar texel
                    const auto img_type = mod_.types.find(m.pointee_type_id);
                    texel_type = format_hlsl_type(resolve_type_desc(mod_, img_type != mod_.types.end() ? img_type->second.sub_type : 0u));
                }
                const std::string tex_u = std::format("{}<{}>", (m.image_dim == SpirvImageDim::Dim3D) ? "RWTexture3D" : "RWTexture2D",
                                                      texel_type);
                slot.target_index = next_u++;
                slot.hlsl_register_kind = 'u';
                ss << tex_u << " " << m.name << " : register(u" << slot.target_index << ", space" << m.set << ");\n";
            } else if (m.kind == VarKind::Sampler) {
                slot.kind = SpirvResourceKind::Sampler;
                slot.target_index = next_s++;
                slot.hlsl_register_kind = 's';
                ss << "SamplerState " << m.name << " : register(s" << slot.target_index << ", space" << m.set << ");\n";
            }
            out_map_.push_back(slot);
        }

        const std::string ep = sanitize_ident(mod_.entry_point, "main");
        const std::string fn_ep = (ep == "main_") ? "main" : ep;
        ss << "\n";
        if (mod_.stage == ShaderStage::Vertex) {
            ss << "struct VSInput {\n";
            for (uint32_t vid : input_var_ids_) {
                const VarMeta& m = vars_.at(vid);
                ss << "    " << format_hlsl_type(resolve_type_desc(mod_, m.pointee_type_id))
                   << " " << m.name << " : TEXCOORD" << m.location << ";\n";
            }
            if (used_builtins_.contains(kBiVertexId) || used_builtins_.contains(kBiVertexIndex) || input_var_ids_.empty()) {
                ss << "    uint sv_vertex_id : SV_VertexID;\n";
            }
            if (used_builtins_.contains(kBiInstanceId) || used_builtins_.contains(kBiInstanceIndex)) {
                ss << "    uint sv_instance_id : SV_InstanceID;\n";
            }
            ss << "};\nstruct VSOutput {\n    float4 gl_Position : SV_Position;\n";
            for (uint32_t vid : output_var_ids_) {
                const VarMeta& m = vars_.at(vid);
                const SpirvTypeDesc td = resolve_type_desc(mod_, m.pointee_type_id);
                const bool flat = m.is_flat || td.scalar == SpirvScalarKind::Int || td.scalar == SpirvScalarKind::UInt;
                ss << "    " << (flat ? "nointerpolation " : "")
                   << format_hlsl_type(td) << " " << m.name << " : TEXCOORD" << m.location << ";\n";
            }
            ss << "};\nVSOutput " << fn_ep << "(VSInput _in) {\n";
        } else if (mod_.stage == ShaderStage::Fragment) {
            ss << "struct PSInput {\n    float4 sv_position : SV_Position;\n";
            for (uint32_t vid : input_var_ids_) {
                const VarMeta& m = vars_.at(vid);
                const SpirvTypeDesc td = resolve_type_desc(mod_, m.pointee_type_id);
                const bool flat = m.is_flat || td.scalar == SpirvScalarKind::Int || td.scalar == SpirvScalarKind::UInt;
                ss << "    " << (flat ? "nointerpolation " : "")
                   << format_hlsl_type(td) << " " << m.name << " : TEXCOORD" << m.location << ";\n";
            }
            ss << "};\nstruct PSOutput {\n";
            if (output_var_ids_.empty()) {
                ss << "    float4 _dummy : SV_Target0;\n";
            } else {
                for (uint32_t vid : output_var_ids_) {
                    const VarMeta& m = vars_.at(vid);
                    ss << "    " << format_hlsl_type(resolve_type_desc(mod_, m.pointee_type_id))
                       << " " << m.name << " : SV_Target" << m.location << ";\n";
                }
            }
            ss << "};\n";
            const std::string ff_param = used_builtins_.contains(kBiFrontFacing) ? ", bool sv_is_front_face : SV_IsFrontFace" : "";
            if (output_var_ids_.size() == 1u) {
                const VarMeta& om = vars_.at(output_var_ids_[0]);
                ss << format_hlsl_type(resolve_type_desc(mod_, om.pointee_type_id))
                   << " " << fn_ep << "(PSInput _in" << ff_param << ") : SV_Target" << om.location << " {\n";
            } else {
                ss << "PSOutput " << fn_ep << "(PSInput _in" << ff_param << ") {\n";
            }
        } else if (mod_.stage == ShaderStage::Compute) {
            ss << "[numthreads(" << mod_.local_size[0] << ", " << mod_.local_size[1] << ", " << mod_.local_size[2] << ")]\n";
            ss << "void " << fn_ep << "(uint3 sv_dispatch_thread_id : SV_DispatchThreadID";
            if (used_builtins_.contains(kBiLocalInvocationId)) ss << ", uint3 sv_group_thread_id : SV_GroupThreadID";
            if (used_builtins_.contains(kBiWorkgroupId)) ss << ", uint3 sv_group_id : SV_GroupID";
            if (used_builtins_.contains(kBiLocalInvocationIndex)) ss << ", uint sv_group_index : SV_GroupIndex";
            ss << ") {\n";
        } else {
            ss << "void " << fn_ep << "() {\n";
        }
    }

    void emit_msl_resources_and_sig(std::ostringstream& ss) {
        uint32_t next_buf = (mod_.stage == ShaderStage::Vertex) ? (opts_.msl_vertex_buffer_base + 1u) : 0u;
        uint32_t next_tex = 0u, next_samp = 0u;
        std::vector<std::string> params;

        if (push_const_var_id_ != 0u) {
            const VarMeta& pc = vars_.at(push_const_var_id_);
            ss << "struct PushConstants {\n";
            emit_struct_block_members(ss, pc.pointee_type_id, lang_, false);
            ss << "};\n\n";
            params.push_back(std::format("constant PushConstants& {} [[buffer({})]]", pc.name, next_buf++));
        }

        for (size_t bi = 0u; bi < binding_var_ids_.size(); ++bi) {
            const VarMeta& m = vars_.at(binding_var_ids_[bi]);
            TargetBindingSlot slot{};
            slot.name = m.name;
            slot.vk_set = m.set;
            slot.vk_binding = m.binding;

            if (m.kind == VarKind::UniformBuffer || m.kind == VarKind::StorageBuffer) {
                const std::string sname = std::format("MtlBlock_{}", bi);
                ss << "struct " << sname << " {\n";
                emit_struct_block_members(ss, m.pointee_type_id, lang_, false);
                ss << "};\n\n";
                slot.kind = (m.kind == VarKind::UniformBuffer) ? SpirvResourceKind::UniformBuffer : SpirvResourceKind::StorageBuffer;
                slot.target_index = next_buf++;
                if (m.kind == VarKind::UniformBuffer) {
                    params.push_back(std::format("constant {}& {} [[buffer({})]]", sname, m.name, slot.target_index));
                } else if (m.readonly) {
                    params.push_back(std::format("const device {}* {} [[buffer({})]]", sname, m.name, slot.target_index));
                } else {
                    params.push_back(std::format("device {}* {} [[buffer({})]]", sname, m.name, slot.target_index));
                }
            } else if (m.kind == VarKind::CombinedSampler || m.kind == VarKind::SampledImage || m.kind == VarKind::StorageImage) {
                slot.kind = (m.kind == VarKind::StorageImage) ? SpirvResourceKind::StorageImage
                          : (m.kind == VarKind::CombinedSampler ? SpirvResourceKind::CombinedImageSampler : SpirvResourceKind::SampledImage);
                const char* access = (m.kind == VarKind::StorageImage)
                    ? (m.writeonly ? "access::write" : "access::read_write")
                    : "access::sample";
                const char* tkind = "texture2d";
                if (m.image_dim == SpirvImageDim::Dim3D) tkind = "texture3d";
                else if (m.image_dim == SpirvImageDim::Cube) tkind = "texturecube";
                else if (m.image_arrayed) tkind = "texture2d_array";
                const char* texel = msl_texel_scalar(m.image_scalar);
                slot.target_index = next_tex++;
                const SpirvTypeDesc ptd = resolve_type_desc(mod_, m.pointee_type_id);
                if (ptd.array_size > 1u) {
                    params.push_back(std::format("array<{}<{}, {}>, {}> {} [[texture({})]]",
                                                 tkind, texel, access, ptd.array_size, m.name, slot.target_index));
                } else {
                    params.push_back(std::format("{}<{}, {}> {} [[texture({})]]", tkind, texel, access, m.name, slot.target_index));
                }
                if (m.kind == VarKind::CombinedSampler) {
                    slot.target_space = next_samp++;
                    if (ptd.array_size > 1u) {
                        params.push_back(std::format("array<sampler, {}> {} [[sampler({})]]", ptd.array_size, m.sampler_name, slot.target_space));
                    } else {
                        params.push_back(std::format("sampler {} [[sampler({})]]", m.sampler_name, slot.target_space));
                    }
                }
            } else if (m.kind == VarKind::Sampler) {
                slot.kind = SpirvResourceKind::Sampler;
                slot.target_index = next_samp++;
                params.push_back(std::format("sampler {} [[sampler({})]]", m.name, slot.target_index));
            }
            out_map_.push_back(slot);
        }

        const std::string ep = sanitize_ident(mod_.entry_point, "main0");
        const std::string fn_ep = (ep == "main_") ? "main0" : ep;
        if (mod_.stage == ShaderStage::Vertex) {
            ss << "struct VertexIn {\n";
            for (uint32_t vid : input_var_ids_) {
                const VarMeta& m = vars_.at(vid);
                ss << "    " << format_msl_type(resolve_type_desc(mod_, m.pointee_type_id))
                   << " " << m.name << " [[attribute(" << m.location << ")]];\n";
            }
            ss << "};\nstruct VertexOut {\n    float4 gl_Position [[position]];\n";
            for (uint32_t vid : output_var_ids_) {
                const VarMeta& m = vars_.at(vid);
                const SpirvTypeDesc td = resolve_type_desc(mod_, m.pointee_type_id);
                const bool flat = m.is_flat || td.scalar == SpirvScalarKind::Int || td.scalar == SpirvScalarKind::UInt;
                ss << "    " << format_msl_type(td) << " " << m.name << " [[user(locn" << m.location << ")]]"
                   << (flat ? " [[flat]]" : "") << ";\n";
            }
            ss << "};\nvertex VertexOut " << fn_ep << "(VertexIn _in [[stage_in]]";
            if (used_builtins_.contains(kBiVertexId) || used_builtins_.contains(kBiVertexIndex)) ss << ",\n    uint sv_vertex_id [[vertex_id]]";
            if (used_builtins_.contains(kBiInstanceId) || used_builtins_.contains(kBiInstanceIndex)) ss << ",\n    uint sv_instance_id [[instance_id]]";
            for (const auto& p : params) ss << ",\n    " << p;
            ss << ") {\n";
        } else if (mod_.stage == ShaderStage::Fragment) {
            ss << "struct FragmentIn {\n    float4 sv_position [[position]];\n";
            for (uint32_t vid : input_var_ids_) {
                const VarMeta& m = vars_.at(vid);
                const SpirvTypeDesc td = resolve_type_desc(mod_, m.pointee_type_id);
                const bool flat = m.is_flat || td.scalar == SpirvScalarKind::Int || td.scalar == SpirvScalarKind::UInt;
                ss << "    " << format_msl_type(td) << " " << m.name << " [[user(locn" << m.location << ")]]"
                   << (flat ? " [[flat]]" : "") << ";\n";
            }
            ss << "};\nstruct FragmentOut {\n";
            if (output_var_ids_.empty()) {
                ss << "    float4 _dummy [[color(0)]];\n";
            } else {
                for (uint32_t vid : output_var_ids_) {
                    const VarMeta& m = vars_.at(vid);
                    ss << "    " << format_msl_type(resolve_type_desc(mod_, m.pointee_type_id))
                       << " " << m.name << " [[color(" << m.location << ")]];\n";
                }
            }
            ss << "};\nfragment ";
            if (output_var_ids_.size() == 1u) {
                ss << format_msl_type(resolve_type_desc(mod_, vars_.at(output_var_ids_[0]).pointee_type_id));
            } else {
                ss << "FragmentOut";
            }
            ss << " " << fn_ep << "(FragmentIn _in [[stage_in]]";
            if (used_builtins_.contains(kBiFrontFacing)) ss << ",\n    bool sv_is_front_face [[front_facing]]";
            for (const auto& p : params) ss << ",\n    " << p;
            ss << ") {\n";
        } else if (mod_.stage == ShaderStage::Compute) {
            ss << "kernel void " << fn_ep << "(uint3 sv_dispatch_thread_id [[thread_position_in_grid]]";
            if (used_builtins_.contains(kBiLocalInvocationId)) ss << ",\n    uint3 sv_group_thread_id [[thread_position_in_threadgroup]]";
            if (used_builtins_.contains(kBiWorkgroupId)) ss << ",\n    uint3 sv_group_id [[threadgroup_position_in_grid]]";
            if (used_builtins_.contains(kBiLocalInvocationIndex)) ss << ",\n    uint sv_group_index [[thread_index_in_threadgroup]]";
            for (const auto& p : params) ss << ",\n    " << p;
            ss << ") {\n";
        } else {
            ss << "kernel void " << fn_ep << "(uint3 sv_dispatch_thread_id [[thread_position_in_grid]]) {\n";
        }
    }

    void emit_wgsl_resources_and_sig(std::ostringstream& ss) {
        uint32_t next_extra = 64u;
        if (push_const_var_id_ != 0u) {
            const VarMeta& pc = vars_.at(push_const_var_id_);
            ss << "struct PushConstants {\n";
            emit_struct_block_members(ss, pc.pointee_type_id, lang_, false);
            ss << "};\n@group(3) @binding(0) var<uniform> " << pc.name << ": PushConstants;\n\n";
        }

        for (uint32_t vid : extra_global_var_ids_) {
            const VarMeta& m = vars_.at(vid);
            const SpirvTypeDesc td = resolve_type_desc(mod_, m.pointee_type_id);
            const char* sc = (m.kind == VarKind::WorkgroupGlobal) ? "workgroup" : "private";
            if (td.array_size > 1u) {
                ss << "var<" << sc << "> " << m.name << ": array<" << format_wgsl_type(td) << ", " << td.array_size << ">;\n";
            } else {
                ss << "var<" << sc << "> " << m.name << ": " << format_wgsl_type(td) << ";\n";
            }
        }

        for (size_t bi = 0u; bi < binding_var_ids_.size(); ++bi) {
            const VarMeta& m = vars_.at(binding_var_ids_[bi]);
            TargetBindingSlot slot{};
            slot.name = m.name;
            slot.vk_set = m.set;
            slot.vk_binding = m.binding;
            slot.target_space = m.set;
            slot.target_index = m.binding;

            if (m.kind == VarKind::UniformBuffer || m.kind == VarKind::StorageBuffer) {
                const std::string sname = std::format("WgslBlock_{}", bi);
                ss << "struct " << sname << " {\n";
                emit_struct_block_members(ss, m.pointee_type_id, lang_, true);
                ss << "};\n";
                if (m.kind == VarKind::UniformBuffer) {
                    slot.kind = SpirvResourceKind::UniformBuffer;
                    ss << "@group(" << m.set << ") @binding(" << m.binding << ") var<uniform> "
                       << m.name << ": " << sname << ";\n\n";
                } else {
                    slot.kind = SpirvResourceKind::StorageBuffer;
                    ss << "@group(" << m.set << ") @binding(" << m.binding << ") var<storage, "
                       << (m.readonly ? "read" : "read_write") << "> " << m.name << ": " << sname << ";\n\n";
                }
            } else if (m.kind == VarKind::CombinedSampler || m.kind == VarKind::SampledImage) {
                slot.kind = (m.kind == VarKind::CombinedSampler) ? SpirvResourceKind::CombinedImageSampler : SpirvResourceKind::SampledImage;
                const char* tk = "texture_2d<f32>";
                if (m.image_dim == SpirvImageDim::Dim3D) tk = "texture_3d<f32>";
                else if (m.image_dim == SpirvImageDim::Cube) tk = "texture_cube<f32>";
                else if (m.image_arrayed) tk = "texture_2d_array<f32>";
                const SpirvTypeDesc ptd = resolve_type_desc(mod_, m.pointee_type_id);
                if (ptd.array_size > 1u) {
                    ss << "@group(" << m.set << ") @binding(" << m.binding << ") var " << m.name
                       << ": binding_array<" << tk << ", " << ptd.array_size << ">;\n";
                } else {
                    ss << "@group(" << m.set << ") @binding(" << m.binding << ") var " << m.name << ": " << tk << ";\n";
                }
                if (m.kind == VarKind::CombinedSampler) {
                    ss << "@group(" << m.set << ") @binding(" << next_extra++ << ") var " << m.sampler_name << ": sampler;\n";
                }
            } else if (m.kind == VarKind::StorageImage) {
                slot.kind = SpirvResourceKind::StorageImage;
                const char* tk = (m.image_dim == SpirvImageDim::Dim3D) ? "texture_storage_3d" : "texture_storage_2d";
                ss << "@group(" << m.set << ") @binding(" << m.binding << ") var " << m.name << ": "
                   << tk << "<" << wgsl_image_format(m.image_format) << ", write>;\n";
            } else if (m.kind == VarKind::Sampler) {
                slot.kind = SpirvResourceKind::Sampler;
                ss << "@group(" << m.set << ") @binding(" << m.binding << ") var " << m.name << ": sampler;\n";
            }
            out_map_.push_back(slot);
        }

        const std::string ep = sanitize_ident(mod_.entry_point, "main");
        const std::string fn_ep = (ep == "main_") ? "main" : ep;
        ss << "\n";
        if (mod_.stage == ShaderStage::Vertex) {
            if (!input_var_ids_.empty()) {
                ss << "struct VertexIn {\n";
                for (uint32_t vid : input_var_ids_) {
                    const VarMeta& m = vars_.at(vid);
                    ss << "    @location(" << m.location << ") " << m.name << ": "
                       << format_wgsl_type(resolve_type_desc(mod_, m.pointee_type_id)) << ",\n";
                }
                ss << "};\n";
            }
            ss << "struct VertexOut {\n    @builtin(position) gl_Position: vec4<f32>,\n";
            for (uint32_t vid : output_var_ids_) {
                const VarMeta& m = vars_.at(vid);
                const SpirvTypeDesc td = resolve_type_desc(mod_, m.pointee_type_id);
                const bool flat = m.is_flat || td.scalar == SpirvScalarKind::Int || td.scalar == SpirvScalarKind::UInt;
                ss << "    @location(" << m.location << ") " << (flat ? "@interpolate(flat) " : "")
                   << m.name << ": " << format_wgsl_type(td) << ",\n";
            }
            ss << "};\n@vertex fn " << fn_ep << "(";
            bool first_p = true;
            if (!input_var_ids_.empty()) { ss << "_in: VertexIn"; first_p = false; }
            if (used_builtins_.contains(kBiVertexId) || used_builtins_.contains(kBiVertexIndex)) {
                ss << (first_p ? "" : ", ") << "@builtin(vertex_index) sv_vertex_id: u32"; first_p = false;
            }
            if (used_builtins_.contains(kBiInstanceId) || used_builtins_.contains(kBiInstanceIndex)) {
                ss << (first_p ? "" : ", ") << "@builtin(instance_index) sv_instance_id: u32";
            }
            ss << ") -> VertexOut {\n";
        } else if (mod_.stage == ShaderStage::Fragment) {
            if (!input_var_ids_.empty()) {
                ss << "struct FragmentIn {\n";
                for (uint32_t vid : input_var_ids_) {
                    const VarMeta& m = vars_.at(vid);
                    const SpirvTypeDesc td = resolve_type_desc(mod_, m.pointee_type_id);
                    const bool flat = m.is_flat || td.scalar == SpirvScalarKind::Int || td.scalar == SpirvScalarKind::UInt;
                    ss << "    @location(" << m.location << ") " << (flat ? "@interpolate(flat) " : "")
                       << m.name << ": " << format_wgsl_type(td) << ",\n";
                }
                ss << "};\n";
            }
            ss << "struct FragmentOut {\n";
            if (output_var_ids_.empty()) {
                ss << "    @location(0) _dummy: vec4<f32>,\n";
            } else {
                for (uint32_t vid : output_var_ids_) {
                    const VarMeta& m = vars_.at(vid);
                    ss << "    @location(" << m.location << ") " << m.name << ": "
                       << format_wgsl_type(resolve_type_desc(mod_, m.pointee_type_id)) << ",\n";
                }
            }
            ss << "};\n@fragment fn " << fn_ep << "(";
            bool first_p = true;
            if (!input_var_ids_.empty()) { ss << "_in: FragmentIn"; first_p = false; }
            if (used_builtins_.contains(kBiFragCoord)) {
                ss << (first_p ? "" : ", ") << "@builtin(position) sv_position: vec4<f32>"; first_p = false;
            }
            if (used_builtins_.contains(kBiFrontFacing)) {
                ss << (first_p ? "" : ", ") << "@builtin(front_facing) sv_is_front_face: bool";
            }
            if (output_var_ids_.size() == 1u) {
                const VarMeta& om = vars_.at(output_var_ids_[0]);
                ss << ") -> @location(" << om.location << ") "
                   << format_wgsl_type(resolve_type_desc(mod_, om.pointee_type_id)) << " {\n";
            } else {
                ss << ") -> FragmentOut {\n";
            }
        } else if (mod_.stage == ShaderStage::Compute) {
            ss << "@compute @workgroup_size(" << mod_.local_size[0] << ", "
               << mod_.local_size[1] << ", " << mod_.local_size[2] << ")\n";
            ss << "fn " << fn_ep << "(@builtin(global_invocation_id) sv_dispatch_thread_id: vec3<u32>";
            if (used_builtins_.contains(kBiLocalInvocationId)) ss << ", @builtin(local_invocation_id) sv_group_thread_id: vec3<u32>";
            if (used_builtins_.contains(kBiWorkgroupId)) ss << ", @builtin(workgroup_id) sv_group_id: vec3<u32>";
            if (used_builtins_.contains(kBiLocalInvocationIndex)) ss << ", @builtin(local_invocation_index) sv_group_index: u32";
            ss << ") {\n";
        } else {
            ss << "@compute @workgroup_size(1, 1, 1) fn " << fn_ep << "() {\n";
        }
    }

    const SpvModule& mod_;
    const SpirvReflection& refl_;
    const ShaderCrossOptions& opts_;
    ShaderTargetLanguage lang_;
    std::vector<TargetBindingSlot>& out_map_;

    std::unordered_set<std::string> used_names_;
    std::unordered_map<uint32_t, VarMeta> vars_;
    std::vector<uint32_t> input_var_ids_;
    std::vector<uint32_t> output_var_ids_;
    std::vector<uint32_t> binding_var_ids_;
    std::vector<uint32_t> extra_global_var_ids_;
    uint32_t push_const_var_id_ = 0u;
    std::unordered_set<uint32_t> used_builtins_;

    std::unordered_map<uint32_t, uint32_t> phi_vars_;
    std::unordered_map<uint64_t, std::vector<PhiCopy>> edge_phi_copies_;
    std::unordered_set<uint32_t> phi_operand_ids_;
    std::unordered_map<uint32_t, uint32_t> cross_block_ssa_;
    std::unordered_map<uint32_t, ExprVal> exprs_;
    std::unordered_set<uint64_t> atomic_member_keys_;
    std::unordered_set<uint32_t> active_blocks_;
    uint32_t cfg_steps_ = 0u;
    std::string cfg_error_;

    uint32_t gl_max_sampler_arr_ = 1u;
    uint32_t gl_max_img_arr_ = 1u;
    uint32_t tmp_counter_ = 0u;
    std::unordered_set<uint16_t> warned_opcodes_;
    std::unordered_map<uint32_t, TexelPointer> texel_pointers_;
    std::unordered_set<uint32_t> atomic_image_vars_;
    std::unordered_set<uint32_t> used_ids_;
    uint32_t translated_insn_count_ = 0u;

    bool need_helper_unpack_snorm_ = false;
    bool need_helper_pack_snorm_ = false;
    bool need_helper_unpack_half_ = false;
    bool need_helper_unpack_unorm4_ = false;
    bool need_helper_inv3_ = false;
    bool need_helper_inv4_ = false;
};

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
    auto mod_res = parse_spirv_module(spv_words);
    if (!mod_res) {
        return std::unexpected(mod_res.error());
    }
    return build_reflection(*mod_res);
}

Result<ShaderCrossResult> ShaderCrossCompiler::transpile_from_reflection(
    const SpirvReflection& refl,
    const ShaderCrossOptions& opts) {
    ShaderCrossResult out{};
    out.target = opts.target;
    out.reflection = refl;
    out.decompiled_body = false;
    out.translated_instruction_count = 0u;

    switch (opts.target) {
        case ShaderTargetLanguage::Glsl460:
            out.source = emit_glsl460_stub(refl, opts, out.remapped_bindings);
            break;
        case ShaderTargetLanguage::HlslSm6:
            out.source = emit_hlsl_sm6_stub(refl, opts, out.remapped_bindings);
            break;
        case ShaderTargetLanguage::Msl23:
            out.source = emit_msl23_stub(refl, opts, out.remapped_bindings);
            break;
        case ShaderTargetLanguage::Wgsl:
            out.source = emit_wgsl_stub(refl, opts, out.remapped_bindings);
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
        if (opcode == kSpvOpEntryPoint && word_count >= 4u) {
            return execution_model_to_stage(spv_words[idx + 1u]);
        }
        if (opcode == kSpvOpFunction) {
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

    auto mod_res = parse_spirv_module(spv_words);
    if (!mod_res) {
        return std::unexpected(mod_res.error());
    }
    const SpvModule& mod = *mod_res;
    const SpirvReflection refl = build_reflection(mod);

    ShaderCrossResult compiled{};
    if (opts.emit_entry_stub && !mod.functions.empty() &&
        (mod.stage == ShaderStage::Vertex || mod.stage == ShaderStage::Fragment || mod.stage == ShaderStage::Compute)) {
        compiled.target = opts.target;
        compiled.reflection = refl;
        SpirvBodyDecompiler decompiler(mod, refl, opts, compiled.remapped_bindings);
        uint32_t insn_count = 0u;
        auto src_res = decompiler.run(insn_count);
        if (!src_res) {
            return std::unexpected(src_res.error());
        }
        if (!src_res->empty()) {
            compiled.source = std::move(*src_res);
            compiled.decompiled_body = true;
            compiled.translated_instruction_count = insn_count;
            cache.store_cross_compiled(key, compiled);
            return compiled;
        }
    }

    auto fallback = transpile_from_reflection(refl, opts);
    if (!fallback) {
        return std::unexpected(fallback.error());
    }
    cache.store_cross_compiled(key, *fallback);
    return fallback;
}

Result<ShaderCrossResult> ShaderCrossCompiler::cross_compile(
    std::span<const uint32_t> spv_words,
    const ShaderCrossOptions& opts) {
    return cross_compile(spv_words, opts, global_shader_cache(), nullptr);
}

} // namespace stratum::rhi
