#pragma once

#include "stratum/core/math.hpp"

#include <algorithm>
#include <cctype>
#include <cstdint>
#include <optional>
#include <string>
#include <string_view>
#include <type_traits>

namespace stratum::rhi {

// Visualization modes supported across PBR, Next-Gen PBR, Terrain, and Foliage pipelines.
// Encoded in bits 24..31 of GpuSceneUniforms::nextgen_flags with zero overhead when Lit (0).
enum class DebugViewMode : uint8_t {
    Lit = 0,
    Wireframe = 1,
    Normals = 2,
    Roughness = 3,
    Metallic = 4,
    Albedo = 5,
    Depth = 6,
    ShadowCascades = 7,
    Overdraw = 8,
    MeshletClusters = 9,
    DdgiProbes = 10,
    ShaderComplexity = 11,
    ReactiveMask = 12,
    Count = 13
};

inline constexpr uint32_t kDebugViewModeCount = static_cast<uint32_t>(DebugViewMode::Count);
inline constexpr uint32_t kNextgenFlagHwWireframe = 1u << 23u;
inline constexpr uint32_t kNextgenDebugModeShift = 24u;

[[nodiscard]] constexpr uint32_t encode_debug_view_flags(DebugViewMode mode,
                                                         bool hw_wireframe = false) noexcept {
    const uint32_t m = (static_cast<uint32_t>(mode) < kDebugViewModeCount)
        ? static_cast<uint32_t>(mode)
        : 0u;
    return (m << kNextgenDebugModeShift) |
           ((mode == DebugViewMode::Wireframe && hw_wireframe) ? kNextgenFlagHwWireframe : 0u);
}

[[nodiscard]] constexpr std::string_view debug_view_mode_name(DebugViewMode mode) noexcept {
    switch (mode) {
        case DebugViewMode::Lit:             return "lit";
        case DebugViewMode::Wireframe:       return "wireframe";
        case DebugViewMode::Normals:         return "normals";
        case DebugViewMode::Roughness:       return "roughness";
        case DebugViewMode::Metallic:        return "metallic";
        case DebugViewMode::Albedo:          return "albedo";
        case DebugViewMode::Depth:           return "depth";
        case DebugViewMode::ShadowCascades:  return "shadow_cascades";
        case DebugViewMode::Overdraw:        return "overdraw";
        case DebugViewMode::MeshletClusters:  return "meshlet_clusters";
        case DebugViewMode::DdgiProbes:       return "ddgi_probes";
        case DebugViewMode::ShaderComplexity: return "shader_complexity";
        case DebugViewMode::ReactiveMask:     return "reactive_mask";
        case DebugViewMode::Count:            break;
    }
    return "lit";
}

[[nodiscard]] constexpr std::string_view debug_view_mode_display_name(DebugViewMode mode) noexcept {
    switch (mode) {
        case DebugViewMode::Lit:             return "Lit";
        case DebugViewMode::Wireframe:       return "Wireframe";
        case DebugViewMode::Normals:         return "Normals";
        case DebugViewMode::Roughness:       return "Roughness";
        case DebugViewMode::Metallic:        return "Metallic";
        case DebugViewMode::Albedo:          return "Albedo";
        case DebugViewMode::Depth:           return "Depth";
        case DebugViewMode::ShadowCascades:  return "Cascades";
        case DebugViewMode::Overdraw:        return "Overdraw";
        case DebugViewMode::MeshletClusters:  return "Clusters";
        case DebugViewMode::DdgiProbes:       return "DDGI";
        case DebugViewMode::ShaderComplexity: return "Complexity";
        case DebugViewMode::ReactiveMask:     return "Reactive";
        case DebugViewMode::Count:            break;
    }
    return "Lit";
}

[[nodiscard]] inline std::optional<DebugViewMode> parse_debug_view_mode(std::string_view sv) {
    std::string lower;
    lower.reserve(sv.size());
    for (char c : sv) {
        if (c == '-' || c == ' ') {
            lower.push_back('_');
        } else {
            lower.push_back(static_cast<char>(std::tolower(static_cast<unsigned char>(c))));
        }
    }
    if (lower == "lit" || lower == "none" || lower == "default") return DebugViewMode::Lit;
    if (lower == "wireframe" || lower == "wire")                 return DebugViewMode::Wireframe;
    if (lower == "normals" || lower == "normal")                 return DebugViewMode::Normals;
    if (lower == "roughness")                                    return DebugViewMode::Roughness;
    if (lower == "metallic" || lower == "metalness")             return DebugViewMode::Metallic;
    if (lower == "albedo" || lower == "base_color")              return DebugViewMode::Albedo;
    if (lower == "depth")                                        return DebugViewMode::Depth;
    if (lower == "shadow_cascades" || lower == "cascades" || lower == "csm")
        return DebugViewMode::ShadowCascades;
    if (lower == "overdraw")                                     return DebugViewMode::Overdraw;
    if (lower == "meshlet_clusters" || lower == "meshlets" || lower == "clusters")
        return DebugViewMode::MeshletClusters;
    if (lower == "ddgi_probes" || lower == "ddgi" || lower == "probes")
        return DebugViewMode::DdgiProbes;
    if (lower == "shader_complexity" || lower == "complexity" || lower == "heat" || lower == "shader_heat")
        return DebugViewMode::ShaderComplexity;
    if (lower == "reactive_mask" || lower == "reactive" || lower == "upscaler_reactive")
        return DebugViewMode::ReactiveMask;
    return std::nullopt;
}

[[nodiscard]] constexpr DebugViewMode cycle_debug_view_mode(DebugViewMode mode,
                                                            int32_t delta = 1) noexcept {
    const int32_t n = static_cast<int32_t>(kDebugViewModeCount);
    const int32_t cur = static_cast<int32_t>(mode) % n;
    int32_t next = (cur + (delta % n) + n) % n;
    return static_cast<DebugViewMode>(next);
}

// 16-byte GPU-ready line vertex shared between pure-CPU DebugDrawBatch and Vulkan debug_line pass.
struct alignas(16) DebugLineVertex {
    float x = 0.0f;
    float y = 0.0f;
    float z = 0.0f;
    uint32_t color = 0xFFFFFFFFu; // Packed RGBA8 (R in low byte, A in high byte)

    constexpr bool operator==(const DebugLineVertex&) const = default;
};
static_assert(sizeof(DebugLineVertex) == 16);
static_assert(std::is_trivially_copyable_v<DebugLineVertex>);

[[nodiscard]] constexpr uint32_t pack_debug_rgba(uint8_t r,
                                                 uint8_t g,
                                                 uint8_t b,
                                                 uint8_t a = 255u) noexcept {
    return (static_cast<uint32_t>(a) << 24u) |
           (static_cast<uint32_t>(b) << 16u) |
           (static_cast<uint32_t>(g) << 8u) |
           static_cast<uint32_t>(r);
}

[[nodiscard]] inline uint32_t pack_debug_color(Float4 rgba) noexcept {
    const auto to_u8 = [](float v) noexcept -> uint8_t {
        const float c = std::clamp(v, 0.0f, 1.0f);
        return static_cast<uint8_t>(c * 255.0f + 0.5f);
    };
    return pack_debug_rgba(to_u8(rgba.x), to_u8(rgba.y), to_u8(rgba.z), to_u8(rgba.w));
}

} // namespace stratum::rhi
