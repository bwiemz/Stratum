#pragma once

#include "stratum/rhi/rhi_device.hpp"
#include "stratum/rhi/shader_cross.hpp"

#include <cstdint>
#include <string>
#include <vector>

namespace stratum::rhi {

// Pure-CPU Apple Metal 2.3/3.0 pipeline, buffer-index, and pixel-format translation helpers.
// Always compiled and unit-tested on Linux, Windows, and macOS!
enum class MtlPixelFormat : uint32_t {
    Invalid = 0u,
    RGBA8Unorm = 70u,
    RGBA8Unorm_sRGB = 71u,
    BGRA8Unorm = 80u,
    RG16Uint = 63u,
    RG16Float = 65u,
    R32Float = 55u,
    RGBA16Float = 115u,
    BC1_RGBA = 130u,
    BC1_RGBA_sRGB = 131u,
    BC3_RGBA = 134u,
    BC3_RGBA_sRGB = 135u,
    BC5_RGUnorm = 142u,
    Depth32Float = 252u,
    Depth24Unorm_Stencil8 = 255u
};

struct MtlVertexAttributePlan {
    uint32_t attribute_index = 0u;
    uint32_t buffer_index = 0u;
    uint32_t byte_offset = 0u;
    std::string format_name;
};

struct MtlBindingEntry {
    std::string name;
    uint32_t vk_set = 0u;
    uint32_t vk_binding = 0u;
    SpirvResourceKind kind = SpirvResourceKind::UniformBuffer;
    uint32_t mtl_index = 0u;         // [[buffer(N)]] / [[texture(N)]] / [[sampler(N)]]
    uint32_t mtl_sampler_index = UINT32_MAX; // secondary [[sampler(M)]] for CombinedImageSampler
};

struct MtlArgumentBindingPlan {
    static constexpr uint32_t kMaxMetalBuffers = 31u;
    static constexpr uint32_t kMaxMetalTextures = 31u;
    static constexpr uint32_t kMaxMetalSamplers = 16u;

    uint32_t vertex_buffer_index = 0u;
    uint32_t push_constant_buffer_index = UINT32_MAX;
    uint32_t buffer_count = 0u;
    uint32_t texture_count = 0u;
    uint32_t sampler_count = 0u;
    std::vector<MtlBindingEntry> entries;
    bool valid = true;
};

struct MtlRenderPipelinePlan {
    uint32_t vertex_stride_bytes = 24u;
    std::vector<MtlVertexAttributePlan> vertex_attributes;
    MtlPixelFormat color_format = MtlPixelFormat::RGBA16Float;
    MtlPixelFormat depth_format = MtlPixelFormat::Depth32Float;
    bool depth_test = true;
    bool depth_write = true;
    bool alpha_blend = false;
    bool winding_ccw = true;
    bool cull_back = true;
};

[[nodiscard]] MtlPixelFormat to_mtl_pixel_format(RhiPixelFormat fmt) noexcept;
[[nodiscard]] Result<MtlArgumentBindingPlan> build_mtl_argument_binding_plan(
    const SpirvReflection& refl,
    uint32_t vertex_buffer_index = 0u);
[[nodiscard]] MtlRenderPipelinePlan build_stratum_pbr_mtl_pipeline_plan(bool alpha_blend = false);

// OS-Guarded Apple Metal RHI Backend (`__APPLE__` + `STRATUM_ENABLE_METAL`, implemented in metal_rhi_backend.mm).
class MetalRhiBackend final : public IRhiDevice {
public:
    MetalRhiBackend() = default;
    ~MetalRhiBackend() override;

    MetalRhiBackend(const MetalRhiBackend&) = delete;
    MetalRhiBackend& operator=(const MetalRhiBackend&) = delete;

    [[nodiscard]] RhiBackendKind backend_kind() const noexcept override { return RhiBackendKind::Metal; }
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

[[nodiscard]] RhiBackendInfo probe_metal_backend();

} // namespace stratum::rhi
