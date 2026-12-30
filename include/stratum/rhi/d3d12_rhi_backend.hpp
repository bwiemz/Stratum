#pragma once

#include "stratum/rhi/rhi_device.hpp"
#include "stratum/rhi/shader_cross.hpp"

#include <cstdint>
#include <string>
#include <vector>

namespace stratum::rhi {

// Pure-CPU Direct3D 12 state, format, root-signature, descriptor-heap, and PSO translation helpers.
// Always compiled and unit-tested on Linux, macOS, and Windows!
enum class D3d12ResourceState : uint32_t {
    Common = 0x0u,
    VertexAndConstantBuffer = 0x1u,
    IndexBuffer = 0x2u,
    RenderTarget = 0x4u,
    UnorderedAccess = 0x8u,
    DepthWrite = 0x10u,
    DepthRead = 0x20u,
    NonPixelShaderResource = 0x40u,
    PixelShaderResource = 0x80u,
    CopyDest = 0x400u,
    CopySource = 0x800u,
    Present = 0x0u,
    RaytracingAccelerationStructure = 0x400000u
};

enum class D3d12DxgiFormat : uint32_t {
    Unknown = 0u,
    R16G16B16A16_Float = 10u,
    R8G8B8A8_Unorm = 28u,
    R8G8B8A8_Unorm_Srgb = 29u,
    R16G16_Float = 34u,
    R16G16_Uint = 36u,
    D32_Float = 40u,
    R32_Float = 41u,
    D24_Unorm_S8_Uint = 45u,
    BC1_Unorm = 71u,
    BC1_Unorm_Srgb = 72u,
    BC3_Unorm = 77u,
    BC3_Unorm_Srgb = 78u,
    BC5_Unorm = 83u,
    B8G8R8A8_Unorm = 87u
};

enum class D3d12RootParamKind : uint8_t {
    RootConstants32Bit = 0,
    DescriptorTableCbvSrvUav = 1,
    DescriptorTableSampler = 2
};

struct D3d12DescriptorRange {
    char register_kind = 'b'; // 'b' (CBV), 't' (SRV), 'u' (UAV), 's' (Sampler)
    uint32_t base_register = 0u;
    uint32_t register_space = 0u;
    uint32_t descriptor_count = 1u; // UINT32_MAX = unbounded bindless range
};

struct D3d12RootParameterDesc {
    D3d12RootParamKind kind = D3d12RootParamKind::DescriptorTableCbvSrvUav;
    uint32_t shader_register = 0u;
    uint32_t register_space = 0u;
    uint32_t num_32bit_values = 0u;
    uint32_t dword_cost = 1u;
    std::vector<D3d12DescriptorRange> ranges;
};

struct D3d12RootSignaturePlan {
    static constexpr uint32_t kMaxRootSignatureDwords = 64u;
    std::vector<D3d12RootParameterDesc> parameters;
    uint32_t total_dwords = 0u;
    bool valid = true;
};

struct D3d12DescriptorHeapPlan {
    uint32_t cbv_srv_uav_count = 0u;
    uint32_t sampler_count = 0u;
    uint32_t rtv_count = 1u;
    uint32_t dsv_count = 1u;
};

struct D3d12InputElementDesc {
    std::string semantic_name;
    uint32_t semantic_index = 0u;
    uint32_t byte_offset = 0u;
    uint32_t format_bytes = 4u;
};

struct D3d12PsoDescPlan {
    std::vector<D3d12InputElementDesc> input_layout;
    uint32_t vertex_stride_bytes = 24u;
    D3d12DxgiFormat rtv_format = D3d12DxgiFormat::R16G16B16A16_Float;
    D3d12DxgiFormat dsv_format = D3d12DxgiFormat::D32_Float;
    bool depth_test = true;
    bool depth_write = true;
    bool alpha_blend = false;
    bool front_counter_clockwise = true;
    bool cull_back = true;
};

struct D3d12BarrierTransition {
    D3d12ResourceState before = D3d12ResourceState::Common;
    D3d12ResourceState after = D3d12ResourceState::Common;
    bool is_noop() const noexcept { return before == after; }
};

[[nodiscard]] D3d12DxgiFormat to_dxgi_format(RhiPixelFormat fmt) noexcept;
[[nodiscard]] Result<D3d12RootSignaturePlan> build_d3d12_root_signature_plan(
    const SpirvReflection& refl);
[[nodiscard]] D3d12DescriptorHeapPlan build_d3d12_descriptor_heap_plan(
    const SpirvReflection& refl,
    uint32_t rtv_count = 1u,
    uint32_t dsv_count = 1u) noexcept;
[[nodiscard]] D3d12PsoDescPlan build_stratum_pbr_d3d12_pso_plan(bool alpha_blend = false);
[[nodiscard]] bool is_valid_d3d12_transition(const D3d12BarrierTransition& tr) noexcept;

// OS-Guarded Direct3D 12 RHI Backend (`_WIN32` + `STRATUM_ENABLE_D3D12`).
class D3d12RhiBackend final : public IRhiDevice {
public:
    D3d12RhiBackend() = default;
    ~D3d12RhiBackend() override;

    D3d12RhiBackend(const D3d12RhiBackend&) = delete;
    D3d12RhiBackend& operator=(const D3d12RhiBackend&) = delete;

    [[nodiscard]] RhiBackendKind backend_kind() const noexcept override { return RhiBackendKind::Direct3D12; }
    [[nodiscard]] const RhiCapabilities& capabilities() const noexcept override { return caps_; }

    [[nodiscard]] Status init(const RhiDeviceConfig& config) override;
    void shutdown() noexcept override;
    [[nodiscard]] bool is_initialized() const noexcept override { return initialized_; }

    [[nodiscard]] Status resize(uint32_t width, uint32_t height) override;
    [[nodiscard]] Result<RhiFrameStats> render_world(
        const ecs::World& world,
        const assets::AssetRegistry& assets) override;
    [[nodiscard]] Status readback_rgba8(
        std::vector<uint8_t>& out_rgba8,
        uint32_t& out_width,
        uint32_t& out_height) override;
    [[nodiscard]] Status dump_ppm(const std::filesystem::path& out_path) override;
    void set_ui_overlay(const RhiUiOverlayData* overlay) noexcept override { ui_overlay_ = overlay; }

private:
    RhiDeviceConfig config_{};
    RhiCapabilities caps_{};
    void* native_state_ = nullptr;
    const RhiUiOverlayData* ui_overlay_ = nullptr;
    bool initialized_ = false;
};

[[nodiscard]] RhiBackendInfo probe_d3d12_backend();

} // namespace stratum::rhi
