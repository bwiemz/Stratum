#pragma once

#include "stratum/render/renderer.hpp"
#include "stratum/rhi/rhi_device.hpp"

#include <memory>

namespace stratum::rhi {

// Thin zero-overhead IRhiDevice adapter wrapping Stratum's primary Vulkan 1.3/1.4 Renderer.
class VkRhiBackend final : public IRhiDevice {
public:
    VkRhiBackend() = default;
    ~VkRhiBackend() override;

    VkRhiBackend(const VkRhiBackend&) = delete;
    VkRhiBackend& operator=(const VkRhiBackend&) = delete;

    [[nodiscard]] RhiBackendKind backend_kind() const noexcept override { return RhiBackendKind::Vulkan; }
    [[nodiscard]] const RhiCapabilities& capabilities() const noexcept override { return caps_; }

    [[nodiscard]] Status init(const RhiDeviceConfig& config) override;
    void shutdown() noexcept override;
    [[nodiscard]] bool is_initialized() const noexcept override;

    [[nodiscard]] Status resize(uint32_t width, uint32_t height) override;
    [[nodiscard]] Result<RhiFrameStats> render_world(
        const ecs::World& world,
        const assets::AssetRegistry& assets) override;
    [[nodiscard]] Status readback_rgba8(
        std::vector<uint8_t>& out_rgba8,
        uint32_t& out_width,
        uint32_t& out_height) override;
    [[nodiscard]] Status dump_ppm(const std::filesystem::path& out_path) override;

    [[nodiscard]] uint64_t allocated_bytes() const noexcept override;
    [[nodiscard]] render::Renderer& renderer() noexcept { return *renderer_; }

private:
    RhiDeviceConfig config_{};
    RhiCapabilities caps_{};
    std::unique_ptr<render::Renderer> renderer_;
};

[[nodiscard]] RhiBackendInfo probe_vulkan_backend();
[[nodiscard]] RhiBackendInfo probe_vulkan_backend(const VkDeviceSelection& selection);
[[nodiscard]] Result<HardwareFeatureReport> probe_vulkan_hardware_feature_report(
    const VkDeviceSelection& selection = {},
    bool probe_upscalers = true);

// Ensures Vulkan & OpenGL backends are registered with the global RHI backend registry.
void register_gpu_rhi_backends() noexcept;

} // namespace stratum::rhi
