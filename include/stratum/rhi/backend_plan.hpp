#pragma once

#include "stratum/assets/asset_registry.hpp"
#include "stratum/core/error.hpp"
#include "stratum/ecs/world.hpp"
#include "stratum/rhi/d3d12_rhi_backend.hpp"
#include "stratum/rhi/metal_rhi_backend.hpp"
#include "stratum/rhi/rhi_device.hpp"
#include "stratum/rhi/wgpu_rhi_backend.hpp"

#include <cstdint>
#include <string>
#include <string_view>
#include <vector>

namespace stratum::rhi {

// Real embedded multi-pass shaders shared directly by the native D3D12 (HLSL SM 6.0),
// Apple Metal (MSL 2.3), and WebGPU (WGSL) backends AND validated in Linux CPU CI!
struct BackendEmbeddedShaderSet {
    std::string_view shadow_vs;
    std::string_view shadow_ps;
    std::string_view sky_vs;
    std::string_view sky_ps;
    std::string_view pbr_vs;
    std::string_view pbr_ps;
    std::string_view terrain_vs;
    std::string_view terrain_ps;
    std::string_view tonemap_vs;
    std::string_view tonemap_ps;
    std::string_view ui_vs;
    std::string_view ui_ps;
    // Unified single-library source for Metal / WGSL pipelines when stages share a module
    std::string_view combined_library;
};

[[nodiscard]] const BackendEmbeddedShaderSet& d3d12_embedded_hlsl_shaders() noexcept;
[[nodiscard]] const BackendEmbeddedShaderSet& metal_embedded_msl_shaders() noexcept;
[[nodiscard]] const BackendEmbeddedShaderSet& wgpu_embedded_wgsl_shaders() noexcept;

enum class BackendResourceState : uint8_t {
    Undefined = 0,
    Common = 1,
    RenderTarget = 2,
    DepthWrite = 3,
    DepthRead = 4,
    ShaderRead = 5,
    CopySource = 6,
    CopyDest = 7,
    Present = 8
};

struct BackendResourcePlan {
    std::string name;
    RhiPixelFormat format = RhiPixelFormat::RGBA8_UNORM;
    uint32_t width = 0u;
    uint32_t height = 0u;
    uint32_t array_layers = 1u;
    bool is_buffer = false;
    uint64_t byte_size = 0ULL;
    BackendResourceState initial_state = BackendResourceState::Common;
};

struct BackendTransitionPlan {
    std::string resource_name;
    BackendResourceState before = BackendResourceState::Common;
    BackendResourceState after = BackendResourceState::Common;
    D3d12ResourceState d3d12_before = D3d12ResourceState::Common;
    D3d12ResourceState d3d12_after = D3d12ResourceState::Common;
};

struct BackendPassPlan {
    std::string name;
    std::string pipeline_name;
    uint32_t viewport_width = 0u;
    uint32_t viewport_height = 0u;
    uint32_t draw_count = 0u;
    uint32_t triangle_count = 0u;
    std::vector<std::string> reads;
    std::vector<std::string> writes;
    std::vector<BackendTransitionPlan> barriers_before;
    uint32_t expected_cbv_count = 0u;
    uint32_t expected_srv_count = 0u;
    uint32_t expected_sampler_count = 0u;
};

struct BackendFramePlan {
    RhiBackendKind backend = RhiBackendKind::Direct3D12;
    uint32_t width = 0u;
    uint32_t height = 0u;
    uint32_t shadow_size = 0u;
    uint32_t total_instances = 0u;
    uint32_t opaque_draws = 0u;
    uint32_t blend_draws = 0u;
    uint32_t terrain_draws = 0u;
    uint32_t ui_draws = 0u;
    uint32_t total_triangles = 0u;
    uint64_t readback_row_pitch_bytes = 0ULL;
    uint64_t readback_total_bytes = 0ULL;
    std::vector<BackendResourcePlan> resources;
    std::vector<BackendPassPlan> passes;
};

struct BackendValidationReport {
    bool valid = false;
    uint32_t passes_validated = 0u;
    uint32_t transitions_validated = 0u;
    uint32_t shaders_validated = 0u;
    std::vector<std::string> errors;
};

// Builds a complete deterministic per-frame command plan, resource table, and barrier state machine
// for Direct3D 12, Metal, or WebGPU from any Stratum ECS World & AssetRegistry.
[[nodiscard]] BackendFramePlan build_backend_frame_plan(
    RhiBackendKind backend,
    const ecs::World& world,
    const assets::AssetRegistry& assets,
    const RhiDeviceConfig& config,
    const RhiUiOverlayData* ui_overlay = nullptr);

// Validates pass order, resource transition state machine, read-before-write hazards,
// root-signature / argument-binding / bind-group parity, and embedded shader syntax/scopes.
[[nodiscard]] BackendValidationReport validate_backend_frame_plan(const BackendFramePlan& plan);

// Structural syntax & balanced-scope validator for HLSL SM 6.0, MSL 2.3, and WGSL shaders.
[[nodiscard]] Status validate_shader_source_structure(
    ShaderTargetLanguage target,
    std::string_view source,
    std::string_view label = "");

} // namespace stratum::rhi
