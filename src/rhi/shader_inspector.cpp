#include "stratum/rhi/shader_inspector.hpp"

#include "stratum/core/hash.hpp"
#include "stratum/core/os.hpp"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <format>
#include <fstream>
#include <sstream>
#include <unordered_map>

namespace stratum::rhi {

namespace {

constexpr uint32_t kSpvMagic = 0x07230203u;

// Selected standard SPIR-V 1.6 opcodes (clean-room numeric constants)
constexpr uint16_t kOpNop = 0u;
constexpr uint16_t kOpSource = 3u;
constexpr uint16_t kOpName = 5u;
constexpr uint16_t kOpMemberName = 6u;
constexpr uint16_t kOpExtension = 10u;
constexpr uint16_t kOpExtInstImport = 11u;
constexpr uint16_t kOpExtInst = 12u;
constexpr uint16_t kOpMemoryModel = 14u;
constexpr uint16_t kOpEntryPoint = 15u;
constexpr uint16_t kOpExecutionMode = 16u;
constexpr uint16_t kOpCapability = 17u;

constexpr uint16_t kOpTypeVoid = 19u;
constexpr uint16_t kOpTypeBool = 20u;
constexpr uint16_t kOpTypeInt = 21u;
constexpr uint16_t kOpTypeFloat = 22u;
constexpr uint16_t kOpTypeVector = 23u;
constexpr uint16_t kOpTypeMatrix = 24u;
constexpr uint16_t kOpTypeImage = 25u;
constexpr uint16_t kOpTypeSampler = 26u;
constexpr uint16_t kOpTypeSampledImage = 27u;
constexpr uint16_t kOpTypeArray = 28u;
constexpr uint16_t kOpTypeRuntimeArray = 29u;
constexpr uint16_t kOpTypeStruct = 30u;
constexpr uint16_t kOpTypePointer = 32u;
constexpr uint16_t kOpTypeFunction = 33u;

constexpr uint16_t kOpConstantTrue = 41u;
constexpr uint16_t kOpConstantFalse = 42u;
constexpr uint16_t kOpConstant = 43u;
constexpr uint16_t kOpConstantComposite = 44u;
constexpr uint16_t kOpFunction = 54u;
constexpr uint16_t kOpFunctionParameter = 55u;
constexpr uint16_t kOpFunctionEnd = 56u;
constexpr uint16_t kOpFunctionCall = 57u;
constexpr uint16_t kOpVariable = 59u;

constexpr uint16_t kOpLoad = 61u;
constexpr uint16_t kOpStore = 62u;
constexpr uint16_t kOpCopyMemory = 63u;
constexpr uint16_t kOpAccessChain = 65u;
constexpr uint16_t kOpInBoundsAccessChain = 66u;
constexpr uint16_t kOpDecorate = 71u;
constexpr uint16_t kOpMemberDecorate = 72u;

constexpr uint16_t kOpVectorExtractDynamic = 77u;
constexpr uint16_t kOpVectorInsertDynamic = 78u;
constexpr uint16_t kOpVectorShuffle = 79u;
constexpr uint16_t kOpCompositeConstruct = 80u;
constexpr uint16_t kOpCompositeExtract = 81u;
constexpr uint16_t kOpCompositeInsert = 82u;
constexpr uint16_t kOpCopyObject = 83u;
constexpr uint16_t kOpTranspose = 84u;

constexpr uint16_t kOpSampledImage = 86u;
constexpr uint16_t kOpImageSampleImplicitLod = 87u;
constexpr uint16_t kOpImageSampleExplicitLod = 88u;
constexpr uint16_t kOpImageSampleDrefImplicitLod = 89u;
constexpr uint16_t kOpImageSampleDrefExplicitLod = 90u;
constexpr uint16_t kOpImageSampleProjImplicitLod = 91u;
constexpr uint16_t kOpImageSampleProjExplicitLod = 92u;
constexpr uint16_t kOpImageSampleProjDrefImplicitLod = 93u;
constexpr uint16_t kOpImageSampleProjDrefExplicitLod = 94u;
constexpr uint16_t kOpImageFetch = 95u;
constexpr uint16_t kOpImageGather = 96u;
constexpr uint16_t kOpImageDrefGather = 97u;
constexpr uint16_t kOpImageRead = 98u;
constexpr uint16_t kOpImageWrite = 99u;
constexpr uint16_t kOpImageQueryFormat = 101u;
constexpr uint16_t kOpImageQuerySizeLod = 103u;
constexpr uint16_t kOpImageQuerySize = 104u;
constexpr uint16_t kOpImageQueryLod = 105u;
constexpr uint16_t kOpImageQueryLevels = 106u;
constexpr uint16_t kOpImageQuerySamples = 107u;

// Conversions & Arithmetic (109..206)
constexpr uint16_t kOpConvertFToU = 109u;
constexpr uint16_t kOpConvertFToS = 110u;
constexpr uint16_t kOpConvertSToF = 111u;
constexpr uint16_t kOpConvertUToF = 112u;
constexpr uint16_t kOpFConvert = 115u;
constexpr uint16_t kOpBitcast = 124u;
constexpr uint16_t kOpSNegate = 126u;
constexpr uint16_t kOpFNegate = 127u;
constexpr uint16_t kOpIAdd = 128u;
constexpr uint16_t kOpFAdd = 129u;
constexpr uint16_t kOpISub = 130u;
constexpr uint16_t kOpFSub = 131u;
constexpr uint16_t kOpIMul = 132u;
constexpr uint16_t kOpFMul = 133u;
constexpr uint16_t kOpUDiv = 134u;
constexpr uint16_t kOpSDiv = 135u;
constexpr uint16_t kOpFDiv = 136u;
constexpr uint16_t kOpUMod = 137u;
constexpr uint16_t kOpSRem = 138u;
constexpr uint16_t kOpSMod = 139u;
constexpr uint16_t kOpFRem = 140u;
constexpr uint16_t kOpFMod = 141u;
constexpr uint16_t kOpVectorTimesScalar = 142u;
constexpr uint16_t kOpMatrixTimesScalar = 143u;
constexpr uint16_t kOpVectorTimesMatrix = 144u;
constexpr uint16_t kOpMatrixTimesVector = 145u;
constexpr uint16_t kOpMatrixTimesMatrix = 146u;
constexpr uint16_t kOpOuterProduct = 147u;
constexpr uint16_t kOpDot = 148u;
constexpr uint16_t kOpLogicalOr = 166u;
constexpr uint16_t kOpLogicalAnd = 167u;
constexpr uint16_t kOpLogicalNot = 168u;
constexpr uint16_t kOpSelect = 169u;
constexpr uint16_t kOpIEqual = 170u;
constexpr uint16_t kOpINotEqual = 171u;
constexpr uint16_t kOpFOrdEqual = 180u;
constexpr uint16_t kOpFOrdNotEqual = 182u;
constexpr uint16_t kOpFOrdLessThan = 184u;
constexpr uint16_t kOpFOrdGreaterThan = 186u;
constexpr uint16_t kOpFOrdLessThanEqual = 188u;
constexpr uint16_t kOpFOrdGreaterThanEqual = 190u;
constexpr uint16_t kOpShiftRightLogical = 194u;
constexpr uint16_t kOpShiftRightArithmetic = 195u;
constexpr uint16_t kOpShiftLeftLogical = 196u;
constexpr uint16_t kOpBitwiseOr = 197u;
constexpr uint16_t kOpBitwiseXor = 198u;
constexpr uint16_t kOpBitwiseAnd = 199u;
constexpr uint16_t kOpNot = 200u;

// Derivatives
constexpr uint16_t kOpDPdx = 207u;
constexpr uint16_t kOpDPdy = 208u;
constexpr uint16_t kOpFwidth = 209u;
constexpr uint16_t kOpDPdxFine = 210u;
constexpr uint16_t kOpDPdyFine = 211u;
constexpr uint16_t kOpFwidthFine = 212u;
constexpr uint16_t kOpDPdxCoarse = 213u;
constexpr uint16_t kOpDPdyCoarse = 214u;
constexpr uint16_t kOpFwidthCoarse = 215u;

// Atomics (227..238)
constexpr uint16_t kOpAtomicLoad = 227u;
constexpr uint16_t kOpAtomicXor = 238u;

// Control Flow
constexpr uint16_t kOpPhi = 245u;
constexpr uint16_t kOpLoopMerge = 246u;
constexpr uint16_t kOpSelectionMerge = 247u;
constexpr uint16_t kOpLabel = 248u;
constexpr uint16_t kOpBranch = 249u;
constexpr uint16_t kOpBranchConditional = 250u;
constexpr uint16_t kOpSwitch = 251u;
constexpr uint16_t kOpKill = 252u;
constexpr uint16_t kOpReturn = 253u;
constexpr uint16_t kOpReturnValue = 254u;
constexpr uint16_t kOpUnreachable = 255u;
constexpr uint16_t kOpDemoteToHelperInvocationEXT = 5380u;
constexpr uint16_t kOpTerminateInvocation = 4416u;

std::string decode_spv_string(std::span<const uint32_t> words, size_t start_idx, size_t end_idx) {
    std::string out;
    for (size_t i = start_idx; i < end_idx; ++i) {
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

bool is_glsl_std450_sfu(uint32_t ext_op) noexcept {
    // GLSL.std.450 transcendental / SFU ops:
    // 13=Sin, 14=Cos, 15=Tan, 16=Asin, 17=Acos, 18=Atan, 19..24=Sinh..Atanh,
    // 25=Atan2, 26=Pow, 27=Exp, 28=Log, 29=Exp2, 30=Log2, 31=Sqrt, 32=InverseSqrt,
    // 33=Determinant, 34=MatrixInverse, 66=Length, 67=Distance, 69=Normalize,
    // 71=Reflect, 72=Refract
    switch (ext_op) {
        case 13u: case 14u: case 15u: case 16u: case 17u: case 18u:
        case 19u: case 20u: case 21u: case 22u: case 23u: case 24u:
        case 25u: case 26u: case 27u: case 28u: case 29u: case 30u:
        case 31u: case 32u: case 33u: case 34u:
        case 66u: case 67u: case 69u: case 71u: case 72u:
            return true;
        default:
            return false;
    }
}

std::string_view glsl_std450_name(uint32_t ext_op) noexcept {
    switch (ext_op) {
        case 1u:  return "Round";
        case 4u:  return "FAbs";
        case 6u:  return "FSign";
        case 8u:  return "Floor";
        case 9u:  return "Ceil";
        case 10u: return "Fract";
        case 13u: return "Sin";
        case 14u: return "Cos";
        case 15u: return "Tan";
        case 16u: return "Asin";
        case 17u: return "Acos";
        case 18u: return "Atan";
        case 25u: return "Atan2";
        case 26u: return "Pow";
        case 27u: return "Exp";
        case 28u: return "Log";
        case 29u: return "Exp2";
        case 30u: return "Log2";
        case 31u: return "Sqrt";
        case 32u: return "InverseSqrt";
        case 37u: return "FMin";
        case 40u: return "FMax";
        case 43u: return "FClamp";
        case 46u: return "FMix";
        case 48u: return "Step";
        case 49u: return "SmoothStep";
        case 50u: return "Fma";
        case 66u: return "Length";
        case 67u: return "Distance";
        case 68u: return "Cross";
        case 69u: return "Normalize";
        case 71u: return "Reflect";
        case 72u: return "Refract";
        default:  return "GlslExtOp";
    }
}

std::string_view spv_opcode_name(uint16_t op) noexcept {
    switch (op) {
        case kOpNop: return "OpNop";
        case kOpSource: return "OpSource";
        case kOpName: return "OpName";
        case kOpMemberName: return "OpMemberName";
        case kOpExtension: return "OpExtension";
        case kOpExtInstImport: return "OpExtInstImport";
        case kOpExtInst: return "OpExtInst";
        case kOpMemoryModel: return "OpMemoryModel";
        case kOpEntryPoint: return "OpEntryPoint";
        case kOpExecutionMode: return "OpExecutionMode";
        case kOpCapability: return "OpCapability";
        case kOpTypeVoid: return "OpTypeVoid";
        case kOpTypeBool: return "OpTypeBool";
        case kOpTypeInt: return "OpTypeInt";
        case kOpTypeFloat: return "OpTypeFloat";
        case kOpTypeVector: return "OpTypeVector";
        case kOpTypeMatrix: return "OpTypeMatrix";
        case kOpTypeImage: return "OpTypeImage";
        case kOpTypeSampler: return "OpTypeSampler";
        case kOpTypeSampledImage: return "OpTypeSampledImage";
        case kOpTypeArray: return "OpTypeArray";
        case kOpTypeRuntimeArray: return "OpTypeRuntimeArray";
        case kOpTypeStruct: return "OpTypeStruct";
        case kOpTypePointer: return "OpTypePointer";
        case kOpTypeFunction: return "OpTypeFunction";
        case kOpConstantTrue: return "OpConstantTrue";
        case kOpConstantFalse: return "OpConstantFalse";
        case kOpConstant: return "OpConstant";
        case kOpConstantComposite: return "OpConstantComposite";
        case kOpFunction: return "OpFunction";
        case kOpFunctionParameter: return "OpFunctionParameter";
        case kOpFunctionEnd: return "OpFunctionEnd";
        case kOpFunctionCall: return "OpFunctionCall";
        case kOpVariable: return "OpVariable";
        case kOpLoad: return "OpLoad";
        case kOpStore: return "OpStore";
        case kOpCopyMemory: return "OpCopyMemory";
        case kOpAccessChain: return "OpAccessChain";
        case kOpInBoundsAccessChain: return "OpInBoundsAccessChain";
        case kOpDecorate: return "OpDecorate";
        case kOpMemberDecorate: return "OpMemberDecorate";
        case kOpVectorExtractDynamic: return "OpVectorExtractDynamic";
        case kOpVectorInsertDynamic: return "OpVectorInsertDynamic";
        case kOpVectorShuffle: return "OpVectorShuffle";
        case kOpCompositeConstruct: return "OpCompositeConstruct";
        case kOpCompositeExtract: return "OpCompositeExtract";
        case kOpCompositeInsert: return "OpCompositeInsert";
        case kOpCopyObject: return "OpCopyObject";
        case kOpTranspose: return "OpTranspose";
        case kOpSampledImage: return "OpSampledImage";
        case kOpImageSampleImplicitLod: return "OpImageSampleImplicitLod";
        case kOpImageSampleExplicitLod: return "OpImageSampleExplicitLod";
        case kOpImageSampleDrefImplicitLod: return "OpImageSampleDrefImplicitLod";
        case kOpImageSampleDrefExplicitLod: return "OpImageSampleDrefExplicitLod";
        case kOpImageSampleProjImplicitLod: return "OpImageSampleProjImplicitLod";
        case kOpImageSampleProjExplicitLod: return "OpImageSampleProjExplicitLod";
        case kOpImageSampleProjDrefImplicitLod: return "OpImageSampleProjDrefImplicitLod";
        case kOpImageSampleProjDrefExplicitLod: return "OpImageSampleProjDrefExplicitLod";
        case kOpImageFetch: return "OpImageFetch";
        case kOpImageGather: return "OpImageGather";
        case kOpImageDrefGather: return "OpImageDrefGather";
        case kOpImageRead: return "OpImageRead";
        case kOpImageWrite: return "OpImageWrite";
        case kOpImageQueryFormat: return "OpImageQueryFormat";
        case kOpImageQuerySizeLod: return "OpImageQuerySizeLod";
        case kOpImageQuerySize: return "OpImageQuerySize";
        case kOpImageQueryLod: return "OpImageQueryLod";
        case kOpImageQueryLevels: return "OpImageQueryLevels";
        case kOpImageQuerySamples: return "OpImageQuerySamples";
        case kOpConvertFToU: return "OpConvertFToU";
        case kOpConvertFToS: return "OpConvertFToS";
        case kOpConvertSToF: return "OpConvertSToF";
        case kOpConvertUToF: return "OpConvertUToF";
        case kOpFConvert: return "OpFConvert";
        case kOpBitcast: return "OpBitcast";
        case kOpSNegate: return "OpSNegate";
        case kOpFNegate: return "OpFNegate";
        case kOpIAdd: return "OpIAdd";
        case kOpFAdd: return "OpFAdd";
        case kOpISub: return "OpISub";
        case kOpFSub: return "OpFSub";
        case kOpIMul: return "OpIMul";
        case kOpFMul: return "OpFMul";
        case kOpUDiv: return "OpUDiv";
        case kOpSDiv: return "OpSDiv";
        case kOpFDiv: return "OpFDiv";
        case kOpUMod: return "OpUMod";
        case kOpSRem: return "OpSRem";
        case kOpSMod: return "OpSMod";
        case kOpFRem: return "OpFRem";
        case kOpFMod: return "OpFMod";
        case kOpVectorTimesScalar: return "OpVectorTimesScalar";
        case kOpMatrixTimesScalar: return "OpMatrixTimesScalar";
        case kOpVectorTimesMatrix: return "OpVectorTimesMatrix";
        case kOpMatrixTimesVector: return "OpMatrixTimesVector";
        case kOpMatrixTimesMatrix: return "OpMatrixTimesMatrix";
        case kOpOuterProduct: return "OpOuterProduct";
        case kOpDot: return "OpDot";
        case kOpLogicalOr: return "OpLogicalOr";
        case kOpLogicalAnd: return "OpLogicalAnd";
        case kOpLogicalNot: return "OpLogicalNot";
        case kOpSelect: return "OpSelect";
        case kOpIEqual: return "OpIEqual";
        case kOpINotEqual: return "OpINotEqual";
        case kOpFOrdEqual: return "OpFOrdEqual";
        case kOpFOrdNotEqual: return "OpFOrdNotEqual";
        case kOpFOrdLessThan: return "OpFOrdLessThan";
        case kOpFOrdGreaterThan: return "OpFOrdGreaterThan";
        case kOpFOrdLessThanEqual: return "OpFOrdLessThanEqual";
        case kOpFOrdGreaterThanEqual: return "OpFOrdGreaterThanEqual";
        case kOpShiftRightLogical: return "OpShiftRightLogical";
        case kOpShiftRightArithmetic: return "OpShiftRightArithmetic";
        case kOpShiftLeftLogical: return "OpShiftLeftLogical";
        case kOpBitwiseOr: return "OpBitwiseOr";
        case kOpBitwiseXor: return "OpBitwiseXor";
        case kOpBitwiseAnd: return "OpBitwiseAnd";
        case kOpNot: return "OpNot";
        case kOpDPdx: return "OpDPdx";
        case kOpDPdy: return "OpDPdy";
        case kOpFwidth: return "OpFwidth";
        case kOpDPdxFine: return "OpDPdxFine";
        case kOpDPdyFine: return "OpDPdyFine";
        case kOpFwidthFine: return "OpFwidthFine";
        case kOpDPdxCoarse: return "OpDPdxCoarse";
        case kOpDPdyCoarse: return "OpDPdyCoarse";
        case kOpFwidthCoarse: return "OpFwidthCoarse";
        case kOpPhi: return "OpPhi";
        case kOpLoopMerge: return "OpLoopMerge";
        case kOpSelectionMerge: return "OpSelectionMerge";
        case kOpLabel: return "OpLabel";
        case kOpBranch: return "OpBranch";
        case kOpBranchConditional: return "OpBranchConditional";
        case kOpSwitch: return "OpSwitch";
        case kOpKill: return "OpKill";
        case kOpReturn: return "OpReturn";
        case kOpReturnValue: return "OpReturnValue";
        case kOpUnreachable: return "OpUnreachable";
        case kOpDemoteToHelperInvocationEXT: return "OpDemoteToHelperInvocation";
        case kOpTerminateInvocation: return "OpTerminateInvocation";
        default: return "";
    }
}

bool opcode_has_type_and_result(uint16_t op) noexcept {
    if (op >= kOpConstantTrue && op <= 52u) return true;
    if (op == kOpFunction || op == kOpFunctionParameter || op == kOpFunctionCall || op == kOpVariable) return true;
    if (op == kOpLoad || op == kOpAccessChain || op == kOpInBoundsAccessChain) return true;
    if (op == kOpExtInst) return true;
    if (op >= kOpVectorExtractDynamic && op <= kOpImageRead) return true;
    if (op >= kOpImageQueryFormat && op <= kOpImageQuerySamples) return true;
    if (op >= kOpConvertFToU && op <= kOpFwidthCoarse) return true;
    if (op == kOpPhi) return true;
    return false;
}

bool opcode_has_result_only(uint16_t op) noexcept {
    return (op >= kOpTypeVoid && op <= kOpTypeFunction) ||
           op == kOpExtInstImport ||
           op == kOpLabel;
}

Status validate_spv_header(std::span<const uint32_t> spv_words) {
    if (spv_words.size() < 5u) {
        return std::unexpected(make_error(
            ErrorCode::ParseError, "SPIR-V buffer too small (minimum 5 header words)"));
    }
    if (spv_words[0] != kSpvMagic) {
        return std::unexpected(make_error(
            ErrorCode::ParseError, "Invalid SPIR-V magic number"));
    }
    return {};
}

} // namespace

Result<ShaderComplexityStats> analyze_spirv_complexity(std::span<const uint32_t> spv_words) {
    if (auto st = validate_spv_header(spv_words); !st) {
        return std::unexpected(st.error());
    }

    ShaderComplexityStats stats{};
    stats.spirv_version_major = (spv_words[1] >> 16u) & 0xFFu;
    stats.spirv_version_minor = (spv_words[1] >> 8u) & 0xFFu;
    stats.spirv_word_count = static_cast<uint32_t>(spv_words.size());
    stats.ssa_id_bound = spv_words[3];

    std::unordered_map<uint32_t, bool> glsl_std450_ids;
    std::unordered_map<uint32_t, uint32_t> type_width; // scalar/vec lanes estimate per type ID

    bool in_function = false;
    uint32_t function_ssa_defs = 0u;
    uint32_t weighted_ssa_lanes = 0u;

    size_t idx = 5u;
    while (idx < spv_words.size()) {
        const uint32_t first = spv_words[idx];
        const uint32_t word_count = first >> 16u;
        const uint16_t opcode = static_cast<uint16_t>(first & 0xFFFFu);
        if (word_count == 0u || idx + word_count > spv_words.size()) {
            return std::unexpected(make_error(
                ErrorCode::ParseError,
                std::format("Corrupt SPIR-V instruction word count {} at word {}", word_count, idx)));
        }

        if (opcode == kOpExtInstImport && word_count >= 3u) {
            const uint32_t res_id = spv_words[idx + 1u];
            const std::string ext_name = decode_spv_string(spv_words, idx + 2u, idx + word_count);
            if (ext_name == "GLSL.std.450") {
                glsl_std450_ids[res_id] = true;
            }
        } else if (opcode == kOpTypeFloat || opcode == kOpTypeInt || opcode == kOpTypeBool) {
            if (word_count >= 2u) {
                type_width[spv_words[idx + 1u]] = 1u;
            }
        } else if (opcode == kOpTypeVector && word_count >= 4u) {
            type_width[spv_words[idx + 1u]] = std::clamp(spv_words[idx + 3u], 1u, 4u);
        } else if (opcode == kOpTypeMatrix && word_count >= 4u) {
            const uint32_t col_w = type_width.contains(spv_words[idx + 2u]) ? type_width[spv_words[idx + 2u]] : 4u;
            type_width[spv_words[idx + 1u]] = col_w * std::clamp(spv_words[idx + 3u], 1u, 4u);
        } else if (opcode == kOpFunction) {
            in_function = true;
        } else if (opcode == kOpFunctionEnd) {
            in_function = false;
        } else if (in_function) {
            ++stats.total_instructions;

            if (opcode_has_type_and_result(opcode) && word_count >= 3u) {
                ++function_ssa_defs;
                const uint32_t tid = spv_words[idx + 1u];
                const auto tw = type_width.find(tid);
                weighted_ssa_lanes += (tw != type_width.end()) ? tw->second : 1u;
            }

            if (opcode == kOpExtInst && word_count >= 5u) {
                const uint32_t ext_set = spv_words[idx + 3u];
                const uint32_t ext_op = spv_words[idx + 4u];
                if (glsl_std450_ids.contains(ext_set) && is_glsl_std450_sfu(ext_op)) {
                    ++stats.sfu_ops;
                } else {
                    ++stats.alu_ops;
                }
            } else if ((opcode >= kOpImageSampleImplicitLod && opcode <= kOpImageRead) ||
                       (opcode >= kOpImageQueryFormat && opcode <= kOpImageQuerySamples)) {
                ++stats.texture_fetches;
            } else if (opcode == kOpLoad || opcode == kOpStore || opcode == kOpCopyMemory ||
                       opcode == kOpAccessChain || opcode == kOpInBoundsAccessChain ||
                       opcode == kOpImageWrite ||
                       (opcode >= kOpAtomicLoad && opcode <= kOpAtomicXor)) {
                ++stats.memory_ops;
            } else if (opcode == kOpBranchConditional || opcode == kOpSwitch ||
                       opcode == kOpLoopMerge || opcode == kOpSelectionMerge ||
                       opcode == kOpKill || opcode == kOpDemoteToHelperInvocationEXT ||
                       opcode == kOpTerminateInvocation) {
                ++stats.branch_ops;
            } else if (opcode == kOpFunctionCall) {
                ++stats.function_calls;
            } else if ((opcode >= kOpVectorExtractDynamic && opcode <= kOpTranspose) ||
                       (opcode >= kOpConvertFToU && opcode <= kOpFwidthCoarse)) {
                // Classify FDiv / derivatives slightly heavier via SFU or ALU
                if (opcode == kOpFDiv || (opcode >= kOpDPdx && opcode <= kOpFwidthCoarse)) {
                    ++stats.sfu_ops;
                } else {
                    ++stats.alu_ops;
                }
            }
        }

        idx += word_count;
    }

    if (auto refl = ShaderCrossCompiler::reflect_spirv(spv_words); refl.has_value()) {
        stats.input_count = static_cast<uint32_t>(refl->inputs.size());
        stats.output_count = static_cast<uint32_t>(refl->outputs.size());
        stats.binding_count = static_cast<uint32_t>(refl->bindings.size());
    }

    // Heuristic VGPR pressure from live SSA lane density (bounded [8..256])
    const uint32_t avg_lanes = (function_ssa_defs > 0u)
        ? std::max(1u, (weighted_ssa_lanes + function_ssa_defs / 2u) / function_ssa_defs)
        : 1u;
    const float raw_vgpr = 8.0f + std::sqrt(static_cast<float>(std::max(function_ssa_defs, 1u))) *
                                      static_cast<float>(avg_lanes) * 1.45f;
    stats.estimated_vgprs = static_cast<uint32_t>(std::clamp(std::round(raw_vgpr), 8.0f, 256.0f));

    // Weighted execution cost model (GPU fragment cost approximation)
    stats.weighted_cost =
        static_cast<float>(stats.alu_ops) * 1.0f +
        static_cast<float>(stats.sfu_ops) * 4.0f +
        static_cast<float>(stats.texture_fetches) * 18.0f +
        static_cast<float>(stats.branch_ops) * 6.0f +
        static_cast<float>(stats.memory_ops) * 1.5f +
        static_cast<float>(stats.function_calls) * 8.0f;

    // Normalize onto [0, 1] using logarithmic compression so tiny unlit shaders,
    // standard PBR, and heavy procedural FBM/POM/Triplanar materials separate crisply.
    // ~20 cost -> ~0.08 (Low/Blue), ~300 cost -> ~0.42 (Medium/Green),
    // ~900 cost -> ~0.68 (High/Yellow), ~2200 cost -> ~0.90 (VeryHigh/Red), >=3500 -> 1.0 (Extreme/White)
    const float log_cost = std::log2(std::max(stats.weighted_cost, 1.0f));
    stats.normalized_heat = std::clamp((log_cost - 3.5f) / 8.5f, 0.0f, 1.0f);

    if (stats.normalized_heat < 0.28f) {
        stats.tier = ShaderComplexityTier::Low;
    } else if (stats.normalized_heat < 0.52f) {
        stats.tier = ShaderComplexityTier::Medium;
    } else if (stats.normalized_heat < 0.72f) {
        stats.tier = ShaderComplexityTier::High;
    } else if (stats.normalized_heat < 0.88f) {
        stats.tier = ShaderComplexityTier::VeryHigh;
    } else {
        stats.tier = ShaderComplexityTier::Extreme;
    }

    return stats;
}

Result<std::string> disassemble_spirv(std::span<const uint32_t> spv_words,
                                      bool prefer_external_tool) {
    if (auto st = validate_spv_header(spv_words); !st) {
        return std::unexpected(st.error());
    }

    if (prefer_external_tool) {
        const std::filesystem::path dis = core::os_find_executable("spirv-dis");
        if (!dis.empty()) {
            static std::atomic<uint64_t> dis_seq{0u};
            const uint64_t h = hash_bytes(spv_words.data(), spv_words.size() * sizeof(uint32_t));
            const std::filesystem::path spv_path = core::os_temp_dir() /
                std::format("stratum_spvdis_{}_{}_{:016x}.spv",
                            core::os_pid(), dis_seq.fetch_add(1u, std::memory_order_relaxed), h);
            struct Cleanup {
                std::filesystem::path p;
                ~Cleanup() noexcept {
                    std::error_code ec;
                    std::filesystem::remove(p, ec);
                }
            } guard{spv_path};

            bool wrote = false;
            {
                std::ofstream ofs(spv_path, std::ios::binary | std::ios::trunc);
                if (ofs.is_open()) {
                    ofs.write(reinterpret_cast<const char*>(spv_words.data()),
                              static_cast<std::streamsize>(spv_words.size() * sizeof(uint32_t)));
                    wrote = ofs.good();
                }
            }
            if (wrote) {
                std::string tool_out;
                auto rc = core::os_run_process(dis, {"--no-color", spv_path.string()}, &tool_out);
                if (rc && *rc == 0 && !tool_out.empty()) {
                    return tool_out;
                }
            }
        }
    }

    // Pure-CPU built-in clean-room SPIR-V disassembler
    std::unordered_map<uint32_t, std::string> names;
    std::unordered_map<uint32_t, bool> glsl_ext_sets;

    size_t idx = 5u;
    while (idx < spv_words.size()) {
        const uint32_t first = spv_words[idx];
        const uint32_t wc = first >> 16u;
        const uint16_t op = static_cast<uint16_t>(first & 0xFFFFu);
        if (wc == 0u || idx + wc > spv_words.size()) {
            return std::unexpected(make_error(
                ErrorCode::ParseError,
                std::format("Corrupt SPIR-V instruction at word {}", idx)));
        }
        if (op == kOpName && wc >= 3u) {
            std::string nm = decode_spv_string(spv_words, idx + 2u, idx + wc);
            if (!nm.empty()) {
                names[spv_words[idx + 1u]] = std::move(nm);
            }
        } else if (op == kOpExtInstImport && wc >= 3u) {
            const std::string ext = decode_spv_string(spv_words, idx + 2u, idx + wc);
            if (ext == "GLSL.std.450") {
                glsl_ext_sets[spv_words[idx + 1u]] = true;
            }
        }
        idx += wc;
    }

    auto fmt_id = [&](uint32_t id) -> std::string {
        if (auto it = names.find(id); it != names.end()) {
            return "%" + it->second;
        }
        return std::format("%{}", id);
    };

    std::ostringstream ss;
    const uint32_t maj = (spv_words[1] >> 16u) & 0xFFu;
    const uint32_t min = (spv_words[1] >> 8u) & 0xFFu;
    ss << "; Stratum Built-In SPIR-V Disassembly\n";
    ss << std::format("; Version: {}.{} | Generator: 0x{:08x} | Bound: {} | Words: {}\n",
                      maj, min, spv_words[2], spv_words[3], spv_words.size());

    idx = 5u;
    while (idx < spv_words.size()) {
        const uint32_t first = spv_words[idx];
        const uint32_t wc = first >> 16u;
        const uint16_t op = static_cast<uint16_t>(first & 0xFFFFu);
        const std::string_view op_sv = spv_opcode_name(op);
        const std::string op_name = op_sv.empty() ? std::format("Op#{}", op) : std::string(op_sv);

        if (op == kOpName && wc >= 3u) {
            ss << "               OpName " << fmt_id(spv_words[idx + 1u]) << " \""
               << decode_spv_string(spv_words, idx + 2u, idx + wc) << "\"\n";
        } else if (op == kOpMemberName && wc >= 4u) {
            ss << "               OpMemberName " << fmt_id(spv_words[idx + 1u]) << " "
               << spv_words[idx + 2u] << " \""
               << decode_spv_string(spv_words, idx + 3u, idx + wc) << "\"\n";
        } else if (op == kOpExtInstImport && wc >= 3u) {
            ss << std::format("{:>14s} = OpExtInstImport \"{}\"\n",
                              fmt_id(spv_words[idx + 1u]),
                              decode_spv_string(spv_words, idx + 2u, idx + wc));
        } else if (op == kOpEntryPoint && wc >= 4u) {
            ss << "               OpEntryPoint " << spv_words[idx + 1u] << " "
               << fmt_id(spv_words[idx + 2u]) << " \""
               << decode_spv_string(spv_words, idx + 3u, idx + wc) << "\"\n";
        } else if (op == kOpExtInst && wc >= 5u) {
            const uint32_t ext_set = spv_words[idx + 3u];
            const uint32_t ext_op = spv_words[idx + 4u];
            ss << std::format("{:>14s} = OpExtInst {} {} ",
                              fmt_id(spv_words[idx + 2u]),
                              fmt_id(spv_words[idx + 1u]),
                              fmt_id(ext_set));
            if (glsl_ext_sets.contains(ext_set)) {
                ss << glsl_std450_name(ext_op);
            } else {
                ss << ext_op;
            }
            for (uint32_t k = 5u; k < wc; ++k) {
                ss << " " << fmt_id(spv_words[idx + k]);
            }
            ss << "\n";
        } else if (opcode_has_type_and_result(op) && wc >= 3u) {
            ss << std::format("{:>14s} = {} {}",
                              fmt_id(spv_words[idx + 2u]),
                              op_name,
                              fmt_id(spv_words[idx + 1u]));
            for (uint32_t k = 3u; k < wc; ++k) {
                if (op == kOpConstant) {
                    float fv = 0.0f;
                    std::memcpy(&fv, &spv_words[idx + k], sizeof(fv));
                    ss << std::format(" 0x{:08x}({:.4g})", spv_words[idx + k], fv);
                } else {
                    ss << " " << fmt_id(spv_words[idx + k]);
                }
            }
            ss << "\n";
        } else if (opcode_has_result_only(op) && wc >= 2u) {
            ss << std::format("{:>14s} = {}", fmt_id(spv_words[idx + 1u]), op_name);
            for (uint32_t k = 2u; k < wc; ++k) {
                ss << " " << spv_words[idx + k];
            }
            ss << "\n";
        } else {
            ss << "               " << op_name;
            for (uint32_t k = 1u; k < wc; ++k) {
                ss << " " << spv_words[idx + k];
            }
            ss << "\n";
        }
        idx += wc;
    }

    return ss.str();
}

Result<ShaderMultiTargetPreview> inspect_spirv_multi_target(
    std::span<const uint32_t> spv_words,
    bool include_disasm,
    bool include_cross_targets,
    bool prefer_external_disasm) {
    auto cpx = analyze_spirv_complexity(spv_words);
    if (!cpx) {
        return std::unexpected(cpx.error());
    }
    auto refl = ShaderCrossCompiler::reflect_spirv(spv_words);
    if (!refl) {
        return std::unexpected(refl.error());
    }

    ShaderMultiTargetPreview out{};
    out.complexity = std::move(*cpx);
    out.reflection = std::move(*refl);

    if (include_disasm) {
        auto dis = disassemble_spirv(spv_words, prefer_external_disasm);
        if (!dis) {
            return std::unexpected(dis.error());
        }
        out.disassembly = std::move(*dis);
    }

    if (include_cross_targets) {
        auto emit_lang = [&](ShaderTargetLanguage lang, std::string& dst) {
            ShaderCrossOptions copts{};
            copts.target = lang;
            if (auto r = ShaderCrossCompiler::transpile_from_reflection(out.reflection, copts); r) {
                dst = std::move(r->source);
            }
        };
        emit_lang(ShaderTargetLanguage::Glsl460, out.glsl_preview);
        emit_lang(ShaderTargetLanguage::HlslSm6, out.hlsl_preview);
        emit_lang(ShaderTargetLanguage::Msl23, out.msl_preview);
        emit_lang(ShaderTargetLanguage::Wgsl, out.wgsl_preview);
    }

    return out;
}

Float3 eval_shader_complexity_heatmap(float heat) noexcept {
    const float t = std::clamp(std::isfinite(heat) ? heat : 0.0f, 0.0f, 1.0f);
    const Float3 c0{0.06f, 0.22f, 0.88f}; // Cold: deep blue
    const Float3 c1{0.04f, 0.78f, 0.86f}; // Low: cyan
    const Float3 c2{0.18f, 0.86f, 0.28f}; // Medium: green
    const Float3 c3{0.98f, 0.88f, 0.14f}; // High: yellow
    const Float3 c4{0.98f, 0.24f, 0.08f}; // VeryHigh: red-orange
    const Float3 c5{1.00f, 0.96f, 0.94f}; // Extreme: hot white

    auto mix3 = [](Float3 a, Float3 b, float k) noexcept -> Float3 {
        return Float3{
            a.x + (b.x - a.x) * k,
            a.y + (b.y - a.y) * k,
            a.z + (b.z - a.z) * k,
        };
    };
    if (t < 0.20f) return mix3(c0, c1, t / 0.20f);
    if (t < 0.42f) return mix3(c1, c2, (t - 0.20f) / 0.22f);
    if (t < 0.65f) return mix3(c2, c3, (t - 0.42f) / 0.23f);
    if (t < 0.86f) return mix3(c3, c4, (t - 0.65f) / 0.21f);
    return mix3(c4, c5, (t - 0.86f) / 0.14f);
}

} // namespace stratum::rhi
