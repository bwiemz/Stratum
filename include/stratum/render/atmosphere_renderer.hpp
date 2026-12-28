#pragma once

#include "stratum/core/error.hpp"
#include "stratum/core/math.hpp"
#include "stratum/render/atmosphere_core.hpp"
#include "stratum/rhi/vk_device.hpp"

#include <array>
#include <cstdint>

namespace stratum::render {

struct alignas(16) GpuAtmosphereUniforms {
    Mat4 view{};
    Mat4 proj{};
    Mat4 view_proj{};
    Mat4 inv_view_proj{};
    Mat4 inv_unjittered_vp{};
    Mat4 prev_view_proj{};
    Mat4 cloud_shadow_vp{};

    Float4 camera_pos_near{};        // xyz=world cam pos (m), w=near_z
    Float4 camera_fwd_far{};         // xyz=cam fwd, w=far_z
    Float4 sun_to_sky_dir_rad{};     // xyz=unit vec toward sun (-light_dir), w=sun angular radius (rad)
    Float4 sun_color_illuminance{};  // rgb=linear sun tint, w=sun_illuminance

    Float4 planet_atmo_params{};     // x=planet_r_km, y=top_r_km, z=cam_alt_km, w=multi_scatter_factor
    Float4 rayleigh_scat_h{};        // rgb=rayleigh_scat_km, w=rayleigh_scale_h_km
    Float4 mie_params{};             // x=mie_scat_km, y=mie_abs_km, z=mie_scale_h_km, w=mie_g
    Float4 ozone_abs_center{};       // rgb=ozone_abs_km, w=ozone_center_km
    Float4 ground_albedo_ozone_hw{}; // rgb=ground_albedo, w=ozone_half_width_km
    Float4 aerial_params{};          // x=aerial_strength, y=aerial_max_dist_km, z=exposure, w=time_sec

    Float4 cloud_layer_params{};     // x=alt_bot_m, y=alt_top_m, z=coverage, w=density
    Float4 cloud_phase_params{};     // x=g0, y=g1, z=phase_blend, w=powder_strength
    Float4 cloud_ms_params{};        // x=ms_atten, y=ms_contrib, z=ms_eccen, w=shadow_strength
    Float4 cloud_wind_scale{};       // xyz=wind_offset_m, w=shape_scale
    Float4 cloud_detail_params{};    // x=detail_scale, y=weather_scale, z=temporal_blend, w=shadow_extent_m
    Float4 ambient_sky_tint{};       // rgb=sky ambient radiance, w=cloud_shadow_enabled

    uint32_t dims_flags[4]{0u, 0u, 0u, 0u};   // render_w, render_h, half_w, half_h
    uint32_t frame_flags[4]{0u, 0u, 0u, 0u};  // frame_index, flags, noise_seed, reserved
};
static_assert(sizeof(GpuAtmosphereUniforms) == 736);

struct AtmosphereFrameInput {
    Mat4 view{};
    Mat4 proj{};
    Mat4 view_proj{};
    Mat4 jittered_view_proj{};
    Mat4 prev_view_proj{};
    Vec3 camera_pos{0.0f, 5.0f, 15.0f};
    Vec3 camera_fwd{0.0f, 0.0f, -1.0f};
    float near_z = 0.1f;
    float far_z = 500.0f;
    Vec3 sun_light_dir{-0.4f, -0.8f, -0.3f}; // Stratum convention: FROM sun TO world
    Float3 sun_color{1.0f, 0.96f, 0.90f};
    float exposure = 1.0f;
    float time_sec = 0.0f;
    uint32_t frame_index = 0u;
    bool enable_atmosphere = false;
    bool enable_clouds = false;
    bool reset_history = false;
    bool debug_view_active = false;
    AtmosphereParams atmo_params{};
    VolumetricCloudParams cloud_params{};
    PhysicalSkyLighting sky_lighting{};
};

struct AtmosphereGpuStats {
    bool active = false;
    bool atmosphere_active = false;
    bool clouds_active = false;
    bool noise_generated = false;
    uint32_t render_width = 0u;
    uint32_t render_height = 0u;
    uint32_t half_width = 0u;
    uint32_t half_height = 0u;
    uint32_t luts_rebuilt_count = 0u;
    float sun_elevation_deg = 0.0f;
    float cloud_coverage = 0.0f;
};

// GPU Sky-Atmosphere (Hillaire 2020 LUTs) + Temporal Multi-Scattering Volumetric Clouds Renderer.
// Pure opt-in subsystem: consumes 0 VRAM and 0 GPU time unless explicitly initialized.
class AtmosphereRenderer {
public:
    static constexpr uint32_t kMaxFramesInFlight = 2u;

    AtmosphereRenderer() = default;
    ~AtmosphereRenderer();

    AtmosphereRenderer(const AtmosphereRenderer&) = delete;
    AtmosphereRenderer& operator=(const AtmosphereRenderer&) = delete;

    [[nodiscard]] Status init(rhi::VkContext* ctx, uint32_t render_width, uint32_t render_height);
    [[nodiscard]] Status resize(uint32_t render_width, uint32_t render_height);
    void reset_history() noexcept;
    void shutdown() noexcept;

    // Binds per-slot input scene HDR, depth, and RenderGraph transient composite output views.
    void update_pass_views(uint32_t slot,
                           VkImageView scene_hdr_view,
                           VkImageView depth_view,
                           VkImageView out_hdr_view);

    // Uploads per-slot AtmosphereUBO and flags dirty LUTs / procedural 3D cloud noise.
    void prepare_frame(uint32_t slot, const AtmosphereFrameInput& input);

    // Records lazy LUTs + lazy 3D noise + per-frame Sky-View/Aerial + half-res Temporal Clouds
    // + 256x256 Cloud Shadow Map + full internal-res Sky/Cloud/Aerial Composite into `out_hdr_view`.
    void record_all(VkCommandBuffer cmd, uint32_t slot);

    [[nodiscard]] bool is_initialized() const noexcept { return initialized_; }
    [[nodiscard]] const AtmosphereGpuStats& gpu_stats() const noexcept { return stats_; }

    [[nodiscard]] const rhi::GpuImage& transmittance_lut() const noexcept { return transmittance_img_; }
    [[nodiscard]] const rhi::GpuImage& skyview_lut() const noexcept { return skyview_img_; }
    [[nodiscard]] const rhi::GpuImage& cloud_shadow_map() const noexcept { return cloud_shadow_img_; }

private:
    struct FrameSlot {
        rhi::GpuBuffer ubo_buf{};
        VkDescriptorSet trans_set = VK_NULL_HANDLE;
        VkDescriptorSet ms_set = VK_NULL_HANDLE;
        VkDescriptorSet skyview_set = VK_NULL_HANDLE;
        VkDescriptorSet aerial_set = VK_NULL_HANDLE;
        VkDescriptorSet noise_set = VK_NULL_HANDLE;
        VkDescriptorSet cloud_set = VK_NULL_HANDLE;
        VkDescriptorSet composite_set = VK_NULL_HANDLE;
        bool clouds_enabled = false;
        bool rebuild_static_luts = false;
        bool rebuild_noise = false;
    };

    [[nodiscard]] Status create_static_images();
    [[nodiscard]] Status create_resolution_images(uint32_t render_w, uint32_t render_h);
    void destroy_resolution_images() noexcept;
    [[nodiscard]] Status create_pipelines();
    void destroy_pipelines() noexcept;
    void write_static_descriptors();

    rhi::VkContext* ctx_ = nullptr;
    bool initialized_ = false;
    uint32_t render_width_ = 0u;
    uint32_t render_height_ = 0u;
    uint32_t half_width_ = 0u;
    uint32_t half_height_ = 0u;

    VkSampler clamp_sampler_ = VK_NULL_HANDLE;
    VkSampler skyview_sampler_ = VK_NULL_HANDLE;
    VkSampler repeat_sampler_ = VK_NULL_HANDLE;

    rhi::GpuImage transmittance_img_{};
    rhi::GpuImage multiscatter_img_{};
    rhi::GpuImage skyview_img_{};
    rhi::GpuImage aerial_img_{};
    rhi::GpuImage base_noise_img_{};
    rhi::GpuImage detail_noise_img_{};
    rhi::GpuImage weather_map_img_{};
    rhi::GpuImage cloud_shadow_img_{};
    std::array<rhi::GpuImage, kMaxFramesInFlight> cloud_history_imgs_{};

    VkDescriptorPool desc_pool_ = VK_NULL_HANDLE;
    VkDescriptorSetLayout trans_set_layout_ = VK_NULL_HANDLE;
    VkDescriptorSetLayout ms_set_layout_ = VK_NULL_HANDLE;
    VkDescriptorSetLayout skyview_set_layout_ = VK_NULL_HANDLE;
    VkDescriptorSetLayout aerial_set_layout_ = VK_NULL_HANDLE;
    VkDescriptorSetLayout noise_set_layout_ = VK_NULL_HANDLE;
    VkDescriptorSetLayout cloud_set_layout_ = VK_NULL_HANDLE;
    VkDescriptorSetLayout composite_set_layout_ = VK_NULL_HANDLE;

    VkPipelineLayout trans_pipe_layout_ = VK_NULL_HANDLE;
    VkPipelineLayout ms_pipe_layout_ = VK_NULL_HANDLE;
    VkPipelineLayout skyview_pipe_layout_ = VK_NULL_HANDLE;
    VkPipelineLayout aerial_pipe_layout_ = VK_NULL_HANDLE;
    VkPipelineLayout noise_pipe_layout_ = VK_NULL_HANDLE;
    VkPipelineLayout cloud_pipe_layout_ = VK_NULL_HANDLE;
    VkPipelineLayout composite_pipe_layout_ = VK_NULL_HANDLE;

    VkPipeline trans_pipeline_ = VK_NULL_HANDLE;
    VkPipeline ms_pipeline_ = VK_NULL_HANDLE;
    VkPipeline skyview_pipeline_ = VK_NULL_HANDLE;
    VkPipeline aerial_pipeline_ = VK_NULL_HANDLE;
    VkPipeline noise_pipeline_ = VK_NULL_HANDLE;
    VkPipeline cloud_pipeline_ = VK_NULL_HANDLE;
    VkPipeline composite_pipeline_ = VK_NULL_HANDLE;

    std::array<FrameSlot, kMaxFramesInFlight> slots_{};

    AtmosphereParams cached_atmo_params_{};
    bool has_cached_atmo_params_ = false;
    uint32_t cached_noise_seed_ = 0u;
    bool noise_generated_ = false;
    bool force_reset_history_ = true;
    bool prev_clouds_on_ = false;
    AtmosphereGpuStats stats_{};
};

} // namespace stratum::render
