#pragma once

#include "stratum/rhi/rhi_device.hpp"
#include "stratum/rhi/shader_cross.hpp"
#include "stratum/rhi/software_rhi_backend.hpp"

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace stratum::rhi {

// Pure-CPU WebGPU (WGSL / Dawn / Emscripten) texture-format, bind-group, and render-pipeline planner.
// Always compiled and unit-tested on Linux, Windows, macOS, Android, iOS, and WebAssembly!
enum class WgpuTextureFormat : uint32_t {
    Undefined = 0u,
    RGBA8Unorm = 1u,
    RGBA8UnormSrgb = 2u,
    BGRA8Unorm = 3u,
    RGBA16Float = 4u,
    RG16Float = 5u,
    RG16Uint = 6u,
    R32Float = 7u,
    Depth32Float = 8u,
    Depth24PlusStencil8 = 9u,
    BC1RGBAUnorm = 10u,
    BC1RGBAUnormSrgb = 11u,
    BC3RGBAUnorm = 12u,
    BC3RGBAUnormSrgb = 13u,
    BC5RGUnorm = 14u
};

enum class WgpuBindingKind : uint8_t {
    UniformBuffer = 0,
    StorageBufferReadOnly = 1,
    StorageBufferReadWrite = 2,
    SampledTexture = 3,
    StorageTexture = 4,
    Sampler = 5
};

struct WgpuBindGroupEntryPlan {
    std::string name;
    uint32_t group = 0u;
    uint32_t binding = 0u;
    WgpuBindingKind kind = WgpuBindingKind::UniformBuffer;
    uint32_t vk_set = 0u;
    uint32_t vk_binding = 0u;
    bool is_depth_texture = false;
    bool is_array_texture = false;
};

struct WgpuBindGroupLayoutPlan {
    static constexpr uint32_t kMaxBindGroups = 4u;
    static constexpr uint32_t kMaxBindingsPerGroup = 16u;

    std::vector<WgpuBindGroupEntryPlan> entries;
    uint32_t group_count = 0u;
    uint32_t push_constant_group = UINT32_MAX;
    uint32_t push_constant_binding = UINT32_MAX;
    bool valid = true;
};

struct WgpuVertexAttributePlan {
    uint32_t shader_location = 0u;
    uint32_t byte_offset = 0u;
    std::string format_name;
};

struct WgpuRenderPipelinePlan {
    uint32_t vertex_stride_bytes = 24u;
    std::vector<WgpuVertexAttributePlan> vertex_attributes;
    WgpuTextureFormat color_format = WgpuTextureFormat::RGBA16Float;
    WgpuTextureFormat depth_format = WgpuTextureFormat::Depth32Float;
    bool depth_test = true;
    bool depth_write = true;
    bool alpha_blend = false;
    bool front_ccw = true;
    bool cull_back = true;
};

[[nodiscard]] WgpuTextureFormat to_wgpu_texture_format(RhiPixelFormat fmt) noexcept;
[[nodiscard]] Result<WgpuBindGroupLayoutPlan> build_wgpu_bind_group_layout_plan(
    const SpirvReflection& refl);
[[nodiscard]] WgpuRenderPipelinePlan build_stratum_pbr_wgpu_pipeline_plan(bool alpha_blend = false);

// WebGPU RHI Backend:
// - Emscripten (`__EMSCRIPTEN__`) / Dawn (`STRATUM_ENABLE_WEBGPU`) native WebGPU path with WGSL pipelines.
// - Honest runtime probe (`probe_webgpu_backend()`) reporting availability without false claims.
// - Optional graceful fallback to SoftwareRhiBackend when `config.allow_software_fallback` is true.
class WgpuRhiBackend final : public IRhiDevice {
public:
    WgpuRhiBackend() = default;
    ~WgpuRhiBackend() override;

    WgpuRhiBackend(const WgpuRhiBackend&) = delete;
    WgpuRhiBackend& operator=(const WgpuRhiBackend&) = delete;

    [[nodiscard]] RhiBackendKind backend_kind() const noexcept override { return RhiBackendKind::WebGPU; }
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

    void set_debug_view_mode(DebugViewMode mode) noexcept override;
    void set_ui_overlay(const RhiUiOverlayData* overlay) noexcept override;
    void set_skinned_meshes(std::span<const RhiSkinnedMeshOverlay> skinned) noexcept override;
    void set_particles(std::span<const RhiParticleBillboard> particles) noexcept override;
    void set_cinematic_post_params(const CinematicPostParams& params) noexcept override;

    [[nodiscard]] uint64_t allocated_bytes() const noexcept override;
    [[nodiscard]] bool is_fallback_active() const noexcept { return fallback_active_; }
    void set_allow_software_fallback(bool allow) noexcept { allow_software_fallback_ = allow; }

private:
    RhiDeviceConfig config_{};
    RhiCapabilities caps_{};
    void* native_state_ = nullptr;
    std::unique_ptr<SoftwareRhiBackend> software_fallback_;
    bool allow_software_fallback_ = false;
    bool fallback_active_ = false;
    bool initialized_ = false;
};

[[nodiscard]] RhiBackendInfo probe_webgpu_backend();

} // namespace stratum::rhi
