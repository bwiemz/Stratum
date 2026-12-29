#pragma once

#include "stratum/core/error.hpp"
#include "stratum/core/math.hpp"
#include "stratum/rhi/shader_cross.hpp"

#include <cstdint>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace stratum::rhi {

enum class ShaderComplexityTier : uint8_t {
    Low = 0,
    Medium = 1,
    High = 2,
    VeryHigh = 3,
    Extreme = 4,
};

[[nodiscard]] constexpr std::string_view shader_complexity_tier_name(ShaderComplexityTier tier) noexcept {
    switch (tier) {
        case ShaderComplexityTier::Low:      return "Low";
        case ShaderComplexityTier::Medium:   return "Medium";
        case ShaderComplexityTier::High:     return "High";
        case ShaderComplexityTier::VeryHigh: return "VeryHigh";
        case ShaderComplexityTier::Extreme:  return "Extreme";
    }
    return "Low";
}

// Clean-room SPIR-V binary static complexity metrics (zero external/Vulkan link deps).
struct ShaderComplexityStats {
    uint32_t spirv_version_major = 1u;
    uint32_t spirv_version_minor = 0u;
    uint32_t spirv_word_count = 0u;
    uint32_t ssa_id_bound = 0u;
    uint32_t total_instructions = 0u;
    uint32_t alu_ops = 0u;
    uint32_t sfu_ops = 0u;
    uint32_t texture_fetches = 0u;
    uint32_t memory_ops = 0u;
    uint32_t branch_ops = 0u;
    uint32_t function_calls = 0u;
    uint32_t estimated_vgprs = 0u;
    uint32_t input_count = 0u;
    uint32_t output_count = 0u;
    uint32_t binding_count = 0u;
    float weighted_cost = 0.0f;
    float normalized_heat = 0.0f; // [0.0, 1.0] mapped to heatmap ramp
    ShaderComplexityTier tier = ShaderComplexityTier::Low;

    bool operator==(const ShaderComplexityStats&) const = default;
};

struct ShaderMultiTargetPreview {
    ShaderComplexityStats complexity{};
    SpirvReflection reflection{};
    std::string disassembly;
    std::string glsl_preview;
    std::string hlsl_preview;
    std::string msl_preview;
    std::string wgsl_preview;
};

// Pure-CPU clean-room SPIR-V word scanner computing instruction, ALU, SFU, texture,
// control-flow, SSA/VGPR pressure, weighted cost, tier, and normalized [0..1] heatmap score.
[[nodiscard]] Result<ShaderComplexityStats> analyze_spirv_complexity(
    std::span<const uint32_t> spv_words);

// Pure-CPU built-in clean-room SPIR-V disassembler (optionally using external `spirv-dis`
// when `prefer_external_tool == true` and available on PATH, with seamless built-in fallback).
[[nodiscard]] Result<std::string> disassemble_spirv(
    std::span<const uint32_t> spv_words,
    bool prefer_external_tool = false);

// Full pure-CPU multi-target inspection (complexity + reflection + disassembly + HLSL/MSL/WGSL).
[[nodiscard]] Result<ShaderMultiTargetPreview> inspect_spirv_multi_target(
    std::span<const uint32_t> spv_words,
    bool include_disasm = true,
    bool include_cross_targets = true,
    bool prefer_external_disasm = false);

// Evaluates the canonical blue -> cyan -> green -> yellow -> orange -> red -> white heatmap color
// for a normalized shader complexity heat value in [0, 1] (matching GPU DebugViewMode::ShaderComplexity).
[[nodiscard]] Float3 eval_shader_complexity_heatmap(float heat) noexcept;

} // namespace stratum::rhi
