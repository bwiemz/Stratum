#pragma once

#include "stratum/rhi/rhi_device.hpp"

#include <cstdint>
#include <span>
#include <unordered_map>
#include <vector>

namespace stratum::rhi {

// Pure-CPU Software Rasterizer RHI Backend (zero GPU/Vulkan/GL/SDL3 dependencies).
// Runs in all presets including `cpu-only-release`, sanitizers, and WebAssembly.
// Features: perspective-correct barycentric triangle rasterization, near-plane clipping,
// Z-buffer, directional shadow map, Cook-Torrance PBR + TBN normal maps + ORM + emissive +
// local point/spot lights, RGBA8/BC texture sampling, 4-layer splat terrain, 4-bone LBS
// skinned meshes, depth-tested billboard particles, analytical sky dome + optional bloom,
// alpha-mask & sorted alpha-blend, height fog, ACES filmic tonemapping, UI overlay
// compositing (solid/textured/SDF), and PPM/PNG output — all tracked under MemoryTag::Render.
class SoftwareRhiBackend final : public IRhiDevice {
public:
    SoftwareRhiBackend() = default;
    ~SoftwareRhiBackend() override;

    SoftwareRhiBackend(const SoftwareRhiBackend&) = delete;
    SoftwareRhiBackend& operator=(const SoftwareRhiBackend&) = delete;

    [[nodiscard]] static RhiCapabilities static_capabilities();

    [[nodiscard]] RhiBackendKind backend_kind() const noexcept override { return RhiBackendKind::Software; }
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
    [[nodiscard]] Status dump_png(const std::filesystem::path& out_path) override;

    [[nodiscard]] uint64_t allocated_bytes() const noexcept override { return tracked_bytes_; }

    void set_exposure(float exposure) noexcept { config_.exposure = exposure; }
    void set_ambient_color(Float3 ambient) noexcept { config_.ambient_color = ambient; }
    void set_bloom(bool enabled, float intensity = 0.35f) noexcept {
        config_.enable_bloom = enabled;
        config_.bloom_intensity = intensity;
    }
    void set_atmosphere_enabled(bool enabled) noexcept { config_.enable_atmosphere = enabled; }
    void set_pbr_maps_enabled(bool enabled) noexcept { config_.enable_pbr_maps = enabled; }
    void set_debug_view_mode(DebugViewMode mode) noexcept override { debug_view_mode_ = mode; }
    void set_ui_overlay(const RhiUiOverlayData* overlay) noexcept override { ui_overlay_ = overlay; }
    void set_skinned_meshes(std::span<const RhiSkinnedMeshOverlay> skinned) noexcept override { skinned_meshes_ = skinned; }
    void set_particles(std::span<const RhiParticleBillboard> particles) noexcept override { particles_ = particles; }
    void set_cinematic_post_params(const CinematicPostParams& params) noexcept override { cinematic_post_ = params; }
    bool invalidate_texture(uint64_t tex_asset_id) noexcept;

private:
    struct CachedTexture {
        uint32_t width = 0u;
        uint32_t height = 0u;
        bool srgb = true;
        std::vector<uint8_t> rgba8;
    };

    struct CachedTerrainVertex {
        Float3 pos{0.0f, 0.0f, 0.0f};
        Float3 normal{0.0f, 1.0f, 0.0f};
        Float3 color{0.4f, 0.4f, 0.4f};
        float roughness = 0.85f;
        float metallic = 0.0f;
    };

    struct CachedTerrainMesh {
        uint64_t revision = 0u;
        std::vector<CachedTerrainVertex> vertices;
        std::vector<uint32_t> indices;
    };

    [[nodiscard]] Status allocate_buffers(uint32_t width, uint32_t height, uint32_t shadow_size);
    void free_buffers() noexcept;
    const CachedTexture* resolve_texture(uint64_t tex_id, const assets::AssetRegistry& assets);

    RhiDeviceConfig config_{};
    RhiCapabilities caps_{};

    Float3* hdr_buf_ = nullptr;
    size_t hdr_bytes_ = 0u;
    float* depth_buf_ = nullptr;
    size_t depth_bytes_ = 0u;
    uint8_t* ldr_rgba8_ = nullptr;
    size_t ldr_bytes_ = 0u;
    float* shadow_buf_ = nullptr;
    size_t shadow_bytes_ = 0u;
    uint32_t shadow_size_ = 512u;
    uint64_t tracked_bytes_ = 0u;

    std::unordered_map<uint64_t, CachedTexture> texture_cache_;
    std::unordered_map<uint64_t, CachedTerrainMesh> terrain_cache_;
    const RhiUiOverlayData* ui_overlay_ = nullptr;
    std::span<const RhiSkinnedMeshOverlay> skinned_meshes_{};
    std::span<const RhiParticleBillboard> particles_{};
    CinematicPostParams cinematic_post_{};
    DebugViewMode debug_view_mode_ = DebugViewMode::Lit;
    bool initialized_ = false;
};

} // namespace stratum::rhi
