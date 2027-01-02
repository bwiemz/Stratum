#pragma once

#include "stratum/assets/asset_registry.hpp"
#include "stratum/core/error.hpp"
#include "stratum/core/math.hpp"
#include "stratum/ecs/world.hpp"
#include "stratum/platform/platform_caps.hpp"
#include "stratum/platform/window.hpp"
#include "stratum/rhi/debug_view.hpp"
#include "stratum/rhi/feature_report.hpp"

#include <cstdint>
#include <filesystem>
#include <memory>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace stratum::rhi {

enum class RhiBackendKind : uint8_t {
    Auto = 0,
    Vulkan = 1,
    OpenGL = 2,
    Direct3D12 = 3,
    Metal = 4,
    Software = 5,
    WebGPU = 6
};

enum class RhiPixelFormat : uint8_t {
    Unknown = 0,
    RGBA8_UNORM,
    RGBA8_SRGB,
    BGRA8_UNORM,
    RGBA16_FLOAT,
    RG16_FLOAT,
    RG16_UINT,
    R32_FLOAT,
    D32_FLOAT,
    D24_UNORM_S8_UINT,
    BC1_UNORM,
    BC1_SRGB,
    BC3_UNORM,
    BC3_SRGB,
    BC5_UNORM
};

[[nodiscard]] constexpr std::string_view to_string(RhiBackendKind kind) noexcept {
    switch (kind) {
        case RhiBackendKind::Auto: return "auto";
        case RhiBackendKind::Vulkan: return "vulkan";
        case RhiBackendKind::OpenGL: return "opengl";
        case RhiBackendKind::Direct3D12: return "d3d12";
        case RhiBackendKind::Metal: return "metal";
        case RhiBackendKind::Software: return "software";
        case RhiBackendKind::WebGPU: return "webgpu";
    }
    return "unknown";
}

[[nodiscard]] bool parse_rhi_backend(std::string_view text, RhiBackendKind& out) noexcept;

struct RhiCapabilities {
    RhiBackendKind backend = RhiBackendKind::Software;
    std::string device_name;
    std::string api_version;
    std::string driver_info;
    bool hardware_accelerated = false;
    bool supports_compute = false;
    bool supports_mesh_shaders = false;
    bool supports_ray_tracing = false;
    bool supports_bindless = false;
    bool supports_headless = true;
    bool supports_shadows = true;
    bool supports_textures = true;
    uint32_t max_texture_dim = 4096u;
    uint64_t dedicated_vram_bytes = 0u;
};

struct RhiBackendInfo {
    RhiBackendKind kind = RhiBackendKind::Software;
    std::string name;
    bool compiled_in = false;
    bool runtime_available = false;
    std::string detail;
    RhiCapabilities caps{};
};

struct RhiDeviceConfig {
    RhiBackendKind preferred_backend = RhiBackendKind::Auto;
    bool headless = true;
    uint32_t width = 1280u;
    uint32_t height = 720u;
    uint32_t shadow_map_size = 1024u;
    float exposure = 1.0f;
    float shadow_ortho_half_extent = 45.0f;
    float shadow_bias = 0.0025f;
    Float3 ambient_color{0.12f, 0.14f, 0.18f};
    bool enable_validation = false;
    bool enable_bloom = false;
    float bloom_intensity = 0.0f;
    bool enable_atmosphere = false;
    bool enable_pbr_maps = true;
    bool allow_software_fallback = false;
    VkDeviceSelection device_selection{};
    platform::PlatformWindow* window = nullptr;
};

struct RhiFrameStats {
    uint32_t total_instances = 0u;
    uint32_t visible_draws = 0u;
    uint32_t triangles_rendered = 0u;
    uint32_t shadow_draws = 0u;
    float cpu_ms = 0.0f;
    float gpu_ms = 0.0f; // Measured by the GPU; stays 0 when the backend has no GPU timer
    uint64_t tracked_memory_bytes = 0u;
    RhiBackendKind active_backend = RhiBackendKind::Software;
};

// Shared pure-CPU scene light / camera snapshot used by Software & OpenGL backends
// to guarantee matching framing, lighting, shadows, and ACES tonemapping with Vulkan.
struct RhiPointLight {
    Float3 position{0.0f, 0.0f, 0.0f};
    Float3 color{1.0f, 1.0f, 1.0f};
    float intensity = 0.0f;
    float range = 10.0f;
};

struct RhiSpotLight {
    Float3 position{0.0f, 0.0f, 0.0f};
    Float3 direction{0.0f, -1.0f, 0.0f};
    Float3 color{1.0f, 1.0f, 1.0f};
    float intensity = 0.0f;
    float range = 12.0f;
    float inner_cos = 0.94f;
    float outer_cos = 0.82f;
};

struct RhiSceneCameraAndLights {
    Vec3 cam_pos{0.0f, 5.0f, 15.0f};
    Vec3 cam_fwd{0.0f, -0.25f, -1.0f};
    Vec3 cam_up{0.0f, 1.0f, 0.0f};
    float fov_deg = 60.0f;
    float near_z = 0.1f;
    float far_z = 500.0f;

    Vec3 sun_dir{-0.4f, -1.0f, -0.3f};
    Float3 sun_color{1.0f, 0.96f, 0.9f};
    float sun_intensity = 3.0f;
    bool sun_cast_shadows = true;
    Float3 ambient_color{0.12f, 0.14f, 0.18f};

    float fog_density = 0.0f;
    float fog_height_falloff = 0.15f;
    float fog_start = 0.0f;
    Float3 fog_color{0.55f, 0.65f, 0.78f};

    std::vector<RhiPointLight> point_lights;
    std::vector<RhiSpotLight> spot_lights;
};

// Pure-RHI UI overlay payload matching `ui::UiVertex` & `ui::UiDrawCmd` so non-Vulkan
// GPU backends (e.g. OpenGL 4.6 Core) render UI natively without circular library deps.
struct alignas(4) RhiUiVertex {
    float pos[2]{0.0f, 0.0f};
    float uv[2]{0.0f, 0.0f};
    uint32_t color = 0xFFFFFFFFu;
    uint32_t flags = 0u; // 0=solid, 1=textured, 2=sdf glyph
};
static_assert(sizeof(RhiUiVertex) == 24);

struct RhiUiDrawCmd {
    uint32_t index_offset = 0u;
    uint32_t index_count = 0u;
    float clip_x = 0.0f;
    float clip_y = 0.0f;
    float clip_w = 0.0f;
    float clip_h = 0.0f;
    uint64_t texture_id = 0ULL;
    bool is_sdf = false;
};

struct RhiUiOverlayData {
    std::span<const RhiUiVertex> vertices;
    std::span<const uint32_t> indices;
    std::span<const RhiUiDrawCmd> commands;
    std::span<const uint8_t> sdf_atlas_r8;
    uint32_t sdf_width = 0u;
    uint32_t sdf_height = 0u;
};

// Pure-RHI skinned vertex & mesh overlay payload so non-Vulkan backends (OpenGL 4.6,
// Software, D3D12, Metal, WebGPU) can perform 4-bone linear-blend skinning directly.
struct RhiSkinnedVertex {
    float pos[3]{0.0f, 0.0f, 0.0f};
    float normal[3]{0.0f, 1.0f, 0.0f};
    float tangent[3]{1.0f, 0.0f, 0.0f};
    float uv[2]{0.0f, 0.0f};
    uint16_t joints[4]{0u, 0u, 0u, 0u};
    float weights[4]{1.0f, 0.0f, 0.0f, 0.0f};
};

struct RhiSkinnedMeshOverlay {
    uint64_t entity_packed_id = 0ULL;
    std::span<const RhiSkinnedVertex> rest_vertices;
    std::span<const uint32_t> indices;
    std::span<const Mat4> bone_matrices;
};

// Pure-RHI camera-facing billboard particle instance for secondary/cross-platform backends.
struct RhiParticleBillboard {
    Float3 position{0.0f, 0.0f, 0.0f};
    float size = 0.25f;
    Float4 color{1.0f, 1.0f, 1.0f, 1.0f};
    float rotation_rad = 0.0f;
    uint64_t texture_id = 0ULL;
    bool additive = true;
};

// Rank 12 Cinematic Post-Processing overrides (SequencePlayer -> EngineRuntime -> Renderer/RHI).
// When `active == false`, all backends execute their exact unmodified fast path (zero overhead,
// bit-exact visual regression golden parity).
struct CinematicPostParams {
    bool active = false;
    float exposure = 1.0f;            // Exposure override (> 0 when active)
    float dof_focus_dist = 10.0f;     // Focus distance in meters
    float dof_aperture = 0.0f;        // 0 = DOF disabled; > 0 enables depth-aware bokeh blur
    float dof_focal_length = 50.0f;   // Lens focal length in mm
    float bloom_intensity = -1.0f;    // < 0 = keep renderer default; >= 0 = override
    float letterbox_aspect = 0.0f;    // 0 = disabled; e.g. 2.39f for 2.39:1 scope bars
    Float4 fade_rgba{0.0f, 0.0f, 0.0f, 0.0f}; // Screen fade overlay (rgb, alpha in [0..1])

    [[nodiscard]] constexpr bool has_dof() const noexcept {
        return active && dof_aperture > 0.0f;
    }

    constexpr bool operator==(const CinematicPostParams&) const = default;
};

// Non-intrusive multi-backend RHI device interface.
// Vulkan 1.3/1.4 remains the zero-overhead primary path inside render::Renderer.
class IRhiDevice {
public:
    virtual ~IRhiDevice() = default;

    [[nodiscard]] virtual RhiBackendKind backend_kind() const noexcept = 0;
    [[nodiscard]] virtual const RhiCapabilities& capabilities() const noexcept = 0;

    [[nodiscard]] virtual Status init(const RhiDeviceConfig& config) = 0;
    virtual void shutdown() noexcept = 0;
    [[nodiscard]] virtual bool is_initialized() const noexcept = 0;

    [[nodiscard]] virtual Status resize(uint32_t width, uint32_t height) = 0;
    [[nodiscard]] virtual Result<RhiFrameStats> render_world(
        const ecs::World& world,
        const assets::AssetRegistry& assets) = 0;
    [[nodiscard]] virtual Status readback_rgba8(
        std::vector<uint8_t>& out_rgba8,
        uint32_t& out_width,
        uint32_t& out_height) = 0;
    [[nodiscard]] virtual Status dump_ppm(const std::filesystem::path& out_path) = 0;
    [[nodiscard]] virtual Status dump_png(const std::filesystem::path& out_path);

    virtual void set_debug_view_mode(DebugViewMode /*mode*/) noexcept {}
    virtual void set_ui_overlay(const RhiUiOverlayData* /*overlay*/) noexcept {}
    virtual void set_skinned_meshes(std::span<const RhiSkinnedMeshOverlay> /*skinned*/) noexcept {}
    virtual void set_particles(std::span<const RhiParticleBillboard> /*particles*/) noexcept {}
    virtual void set_cinematic_post_params(const CinematicPostParams& /*params*/) noexcept {}

    [[nodiscard]] virtual uint64_t allocated_bytes() const noexcept { return 0u; }
};

using RhiDeviceFactoryFn = std::unique_ptr<IRhiDevice> (*)();
using RhiBackendProbeFn = RhiBackendInfo (*)();

// Registers a backend factory & probe into the process-wide capability registry.
void register_rhi_backend(RhiBackendKind kind,
                          RhiDeviceFactoryFn factory,
                          RhiBackendProbeFn probe) noexcept;

// Enumerates all 6 concrete RHI backends (Vulkan, OpenGL, Direct3D12, Metal, WebGPU, Software).
[[nodiscard]] std::vector<RhiBackendInfo> enumerate_rhi_backends();

// Resolves `RhiBackendKind::Auto` using host platform capabilities & runtime availability.
[[nodiscard]] RhiBackendKind resolve_rhi_backend(RhiBackendKind requested) noexcept;
[[nodiscard]] RhiBackendKind resolve_rhi_backend_from(
    RhiBackendKind requested,
    std::span<const RhiBackendInfo> backends) noexcept;

// Creates a concrete IRhiDevice for `requested` (resolving `Auto` automatically).
[[nodiscard]] Result<std::unique_ptr<IRhiDevice>> create_rhi_device(
    RhiBackendKind requested = RhiBackendKind::Auto);

// Shared helpers for camera/light extraction, OpenGL projection matrices, ACES tonemapping, and PPM output.
[[nodiscard]] RhiSceneCameraAndLights extract_rhi_scene_camera_and_lights(
    const ecs::World& world,
    Float3 default_ambient);

[[nodiscard]] Mat4 make_perspective_gl(float fov_y_rad, float aspect, float near_z, float far_z) noexcept;
[[nodiscard]] Mat4 make_ortho_gl(float left, float right, float bottom, float top, float near_z, float far_z) noexcept;

[[nodiscard]] Float3 aces_filmic_tonemap(Float3 hdr) noexcept;
[[nodiscard]] Float3 linear_to_srgb(Float3 linear_rgb) noexcept;
[[nodiscard]] Status write_rgba8_ppm(const std::filesystem::path& out_path,
                                     std::span<const uint8_t> rgba8,
                                     uint32_t width,
                                     uint32_t height);

} // namespace stratum::rhi
