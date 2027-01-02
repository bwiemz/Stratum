#pragma once

#include "stratum/assets/asset_registry.hpp"
#include "stratum/core/error.hpp"
#include "stratum/core/frame_debugger.hpp"
#include "stratum/core/large_world_coords.hpp"
#include "stratum/core/math.hpp"
#include "stratum/ecs/world.hpp"
#include "stratum/platform/window.hpp"
#include "stratum/render/atmosphere_renderer.hpp"
#include "stratum/render/cloth_hair_renderer.hpp"
#include "stratum/render/ddgi_renderer.hpp"
#include "stratum/render/foliage_renderer.hpp"
#include "stratum/render/gi_core.hpp"
#include "stratum/render/lighting.hpp"
#include "stratum/render/particles.hpp"
#include "stratum/render/ray_tracing_renderer.hpp"
#include "stratum/render/render_graph.hpp"
#include "stratum/render/rt_core.hpp"
#include "stratum/render/terrain_renderer.hpp"
#include "stratum/render/upscaler.hpp"
#include "stratum/render/upscaler_core.hpp"
#include "stratum/render/virtual_geometry_renderer.hpp"
#include "stratum/render/virtual_texture_renderer.hpp"
#include "stratum/rhi/debug_view.hpp"
#include "stratum/rhi/feature_report.hpp"
#include "stratum/rhi/pipeline_prewarm.hpp"
#include "stratum/rhi/rhi_device.hpp"
#include "stratum/rhi/shader_inspector.hpp"
#include "stratum/rhi/shader_paths.hpp"
#include "stratum/rhi/vk_abi.hpp"
#include "stratum/rhi/vk_device.hpp"

#include <array>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <functional>
#include <memory>
#include <optional>
#include <span>
#include <unordered_map>
#include <vector>

namespace stratum {
class JobSystem;
}

namespace stratum::render {

struct alignas(16) GpuInstanceData {
    float model_rows[12]{}; // 3x4 row-major affine matrix (48B)
    uint32_t mesh_id = 0;
    uint32_t material_id = 0;
    uint32_t color_rgba8 = 0xFFFFFFFFu;
    uint32_t flags = 1u; // bit 0: visible, bit 1: cast_shadows, bits 8..9: lod_bias
};
static_assert(sizeof(GpuInstanceData) == 64);

struct alignas(16) GpuPrevTransform {
    float model_rows[12]{};
    uint32_t pad[4]{0, 0, 0, 0};
};
static_assert(sizeof(GpuPrevTransform) == 64);

struct alignas(16) GpuMeshDesc {
    float sphere[4]{0.0f, 0.0f, 0.0f, 0.0f}; // xyz = local center, w = radius
    uint32_t index_offset = 0;
    uint32_t index_count = 0;
    int32_t vertex_offset = 0;
    uint32_t pad = 0;
};
static_assert(sizeof(GpuMeshDesc) == 32);

struct alignas(16) GpuMeshLodDesc {
    assets::MeshLodInfo lods[assets::kMaxMeshLods]{};
    uint32_t lod_count = 0;
    uint32_t pad[3]{0, 0, 0};
};
static_assert(sizeof(GpuMeshLodDesc) == 112);

struct alignas(16) GpuMaterialData {
    float base_color[4]{1.0f, 1.0f, 1.0f, 1.0f};
    float metallic = 0.0f;
    float roughness = 0.5f;
    float emissive = 0.0f;
    uint32_t flags = 0;
    uint32_t albedo_tex_idx = 0;
    uint32_t normal_tex_idx = 1;
    uint32_t orm_tex_idx = 2;
    uint32_t emissive_tex_idx = 3;
    float clearcoat = 0.0f;
    float clearcoat_roughness = 0.1f;
    float sheen = 0.0f;
    float subsurface = 0.0f;
    float sheen_color_cutoff[4]{1.0f, 1.0f, 1.0f, 0.5f};      // xyz=sheen_color, w=alpha_cutoff
    float subsurface_color_mode[4]{1.0f, 0.25f, 0.15f, 0.0f}; // xyz=subsurface_color, w=float(alpha_mode)
};
static_assert(sizeof(GpuMaterialData) == 96);

inline constexpr uint32_t kRendererMaterialParamStride = 16u;

struct CustomMaterialParamSlot {
    std::string name;
    uint32_t slot_index = 0u; // [0 .. kRendererMaterialParamStride - 1]
    uint8_t value_kind = 0u;  // 0=Float, 2=Vec3, 3=Vec4
    Float4 default_value{0.0f, 0.0f, 0.0f, 1.0f};
};

// Descriptor for non-blocking background compilation & lazy encounter prewarm of custom .stmat shaders.
struct CustomMaterialSourceDesc {
    uint64_t material_id = 0ULL;
    uint64_t material_graph_hash = 0ULL;
    uint64_t content_hash = 0ULL;
    bool alpha_blend = false;
    std::string debug_name = "custom_material.frag";
    std::vector<CustomMaterialParamSlot> parameter_slots;
    // Provide EITHER precompiled SPIR-V words OR a pure-CPU background SPIR-V compiler callback.
    std::vector<uint32_t> spv_words;
    std::function<Result<std::vector<uint32_t>>(const std::atomic<bool>& cancelled)> spv_compiler_fn;
};

struct alignas(16) GpuSceneUniforms {
    Mat4 view{};
    Mat4 proj{};
    Mat4 view_proj{};
    Mat4 light_view_proj{};
    Vec4 cam_frustum[6]{};
    Vec4 light_frustum[6]{};
    Float4 camera_pos{0.0f, 0.0f, 0.0f, 1.0f};    // w = exposure
    Float4 sun_dir{-0.4f, -1.0f, -0.3f, 3.0f};    // w = intensity
    Float4 sun_color{1.0f, 0.96f, 0.9f, 0.0025f}; // w = shadow_bias
    Float4 ambient_color{0.12f, 0.14f, 0.18f, 1.0f};
    uint32_t instance_count = 0;
    uint32_t width = 1280;
    uint32_t height = 720;
    uint32_t shadow_res = 2048;
    // Next-Gen extensions
    Mat4 inv_proj{};
    Mat4 inv_view_proj{};
    Mat4 prev_view_proj{};
    Mat4 jittered_view_proj{};
    Float4 gi_origin{-32.0f, -4.0f, -32.0f, 2.0f}; // xyz = world min, w = cell_size
    Float4 gi_extent{64.0f, 16.0f, 64.0f, 0.0f};
    Float4 post_params{0.0f, 0.0f, 0.0f, 0.0f};    // x=ssao, y=bloom, z=taa_blend, w=ssr
    uint32_t nextgen_flags = 0;
    uint32_t frame_index = 0;
    float jitter_x = 0.0f;
    float jitter_y = 0.0f;
};

struct RendererConfig {
    rhi::RhiBackendKind backend = rhi::RhiBackendKind::Auto;
    bool headless = true;
    uint32_t width = 1280;
    uint32_t height = 720;
    bool enable_validation = false;
    bool require_validation = false;
    bool enable_sync_validation = false;
    bool enable_best_practices = false;
    bool enable_gpu_assisted = false;
    std::vector<std::string> allowed_validation_vuids;
    rhi::VkDeviceSelection device_selection{};
    bool enable_hdr_swapchain = false;
    uint32_t shadow_map_size = 2048;
    uint32_t csm_shadow_map_size = 1024;
    float exposure = 1.0f;
    float shadow_ortho_half_extent = 45.0f;
    float shadow_bias = 0.0025f;
    Float3 ambient_color{0.12f, 0.14f, 0.18f};
    platform::PlatformWindow* window = nullptr;

    // Phase 2 Next-Gen & Rank 11 Advanced Lighting feature toggles (default false for Phase 1 baseline)
    bool enable_bindless_textures = false;
    bool enable_meshlets = false;
    bool enable_gi = false;
    bool enable_ssr = false;
    bool enable_ssao = false;
    bool enable_bloom = false;
    bool enable_taa = false;
    bool enable_advanced_lighting = false;
    bool enable_particles = true;

    // Phase 3 opt-in feature toggles (default false for zero regression on P1/P2 baselines)
    bool enable_ddgi = false;
    DdgiVolumeConfig ddgi_config{};
    bool enable_virtual_geometry = false;
    bool prefer_mesh_shaders = true;
    float vgeo_error_threshold_px = 1.5f;
    uint32_t vgeo_min_mesh_triangles = 256u;
    bool enable_virtual_texturing = false;
    uint64_t vt_max_physical_vram_bytes = 16ULL * 1024ULL * 1024ULL;
    uint32_t vt_max_uploads_per_frame = 12u;
    float vt_mip_bias = 0.0f;
    bool enable_ray_tracing = false;
    bool rt_shadows = true;
    bool rt_reflections = true;
    bool rt_gi = true;
    RtQualityConfig rt_config{};
    bool enable_upscaling = false;
    UpscalerBackend upscaler_backend = UpscalerBackend::Auto;
    UpscalerQuality upscaler_quality = UpscalerQuality::Quality;
    float upscaler_sharpness = 0.35f;
    bool upscaler_bilinear_only = false;
    uint32_t upscaler_circuit_breaker_threshold = 1u;
    bool enable_cloth_hair = false;
    bool enable_atmosphere = false;
    bool enable_volumetric_clouds = false;
    bool enable_pbr_maps = true;
    // P2 Rank 16: Subtracts double-precision camera world translation BEFORE narrowing to float32
    // so GPU vertices, shadows, terrain, and velocity retain sub-millimeter precision at +/-100 km.
    bool enable_camera_relative_rendering = false;
    std::filesystem::path pipeline_cache_dir;
    bool enable_pipeline_cache = true;
    bool enable_async_pipeline_prewarm = true;
    uint32_t prewarm_worker_threads = 1u;
    double hitch_threshold_ms = 33.33;
    // Per-frame GPU mesh+texture streaming upload byte budget (0 = unlimited).
    // Always uploads at least 1 mesh/texture when pending so large assets never starve.
    uint64_t streaming_upload_budget_bytes_per_frame = 0ULL;

    bool operator==(const RendererConfig&) const = default;

    void enable_nextgen_defaults() noexcept {
        enable_bindless_textures = true;
        enable_meshlets = true;
        enable_gi = true;
        enable_ssr = true;
        enable_ssao = true;
        enable_bloom = true;
        enable_taa = true;
        enable_advanced_lighting = true;
        enable_particles = true;
    }

    [[nodiscard]] static RendererConfig nextgen_defaults() noexcept {
        RendererConfig cfg{};
        cfg.enable_nextgen_defaults();
        return cfg;
    }

    void enable_p3_defaults() noexcept {
        enable_nextgen_defaults();
        enable_ddgi = true;
        enable_virtual_geometry = true;
        enable_virtual_texturing = true;
        enable_ray_tracing = true;
        rt_shadows = true;
        rt_reflections = true;
        rt_gi = true;
        enable_upscaling = true;
        upscaler_backend = UpscalerBackend::Auto;
        upscaler_quality = UpscalerQuality::Quality;
        upscaler_sharpness = 0.35f;
        upscaler_bilinear_only = false;
        enable_cloth_hair = true;
        enable_atmosphere = true;
        enable_volumetric_clouds = true;
    }

    [[nodiscard]] static RendererConfig p3_defaults() noexcept {
        RendererConfig cfg{};
        cfg.enable_p3_defaults();
        return cfg;
    }
};

struct FrameStats {
    uint32_t total_instances = 0;
    uint32_t main_visible_draws = 0;
    uint32_t shadow_visible_draws = 0;
    uint32_t meshlet_visible_draws = 0;
    uint32_t custom_material_draws = 0;
    uint32_t custom_material_pipelines = 0;
    uint32_t lod_draw_counts[3]{0, 0, 0};
    float cull_ms = 0.0f;
    float shadow_ms = 0.0f;
    float pbr_ms = 0.0f;
    float ssao_ms = 0.0f;
    float gi_ms = 0.0f;
    float ddgi_ms = 0.0f;
    float vgeo_ms = 0.0f;
    float vt_ms = 0.0f;
    float rt_ms = 0.0f;
    float upscale_ms = 0.0f;
    float cloth_hair_ms = 0.0f;
    float clouds_atmo_ms = 0.0f;
    float bloom_ms = 0.0f;
    float taa_ms = 0.0f;
    float tonemap_ms = 0.0f;
    float total_gpu_ms = 0.0f;
    float cpu_record_ms = 0.0f;
    uint32_t vgeo_visible_clusters = 0u;
    uint32_t vgeo_culled_clusters = 0u;
    bool vgeo_mesh_shader_active = false;
    uint32_t vt_resident_tiles = 0u;
    uint32_t vt_streamed_tiles = 0u;
    uint32_t vt_evicted_tiles = 0u;
    uint32_t rt_blas_count = 0u;
    uint32_t rt_tlas_instances = 0u;
    bool rt_active = false;
    bool upscale_active = false;
    uint32_t render_width = 0u;
    uint32_t render_height = 0u;
    UpscalerBackend active_upscaler = UpscalerBackend::NativeTsr;
    bool cloth_hair_active = false;
    uint32_t active_cloth_vertices = 0u;
    uint32_t active_hair_strands = 0u;
    bool atmosphere_active = false;
    bool volumetric_clouds_active = false;
    bool pipeline_cache_warm = false;
    uint64_t pipeline_cache_bytes = 0u;
    uint64_t shader_cache_hits = 0u;
    uint64_t shader_cache_misses = 0u;
    uint64_t streaming_gpu_upload_bytes = 0ULL;
    uint32_t streaming_pending_gpu_uploads = 0u;
    uint64_t streaming_mesh_compactions_total = 0ULL;
};

// M2 Skinning Hook
struct SkinningDispatchContext {
    VkCommandBuffer cmd = VK_NULL_HANDLE;
    uint32_t frame_slot = 0;
    const rhi::VkDispatchTable* vk = nullptr;
};
using SkinningCallback = void (*)(const SkinningDispatchContext& ctx, void* user_data);

struct SkinnedTargetSlice {
    VkBuffer vertex_buffer = VK_NULL_HANDLE;
    VkDeviceSize byte_offset = 0;
    uint32_t vertex_offset = 0;
    uint32_t gpu_mesh_id = 0;
    uint64_t vertex_buffer_generation = 0ULL;
};

// M3 Overlay Hook
struct OverlayRenderContext {
    VkCommandBuffer cmd = VK_NULL_HANDLE;
    VkImageView target_view = VK_NULL_HANDLE;
    VkFormat color_format = VK_FORMAT_UNDEFINED;
    VkImageView depth_view = VK_NULL_HANDLE;
    VkFormat depth_format = VK_FORMAT_UNDEFINED;
    uint32_t width = 0;
    uint32_t height = 0;
    Mat4 view_proj{};
};
using OverlayCallback = void (*)(const OverlayRenderContext& ctx, void* user_data);

class Renderer {
public:
    static constexpr uint32_t kMaxFramesInFlight = 2;
    static constexpr uint32_t kMaxBindlessTextures = 1024;
    static constexpr uint32_t kFallbackTextureSlots = 64;
    static constexpr uint32_t kBloomMips = 5;

    Renderer() = default;
    ~Renderer();

    Renderer(const Renderer&) = delete;
    Renderer& operator=(const Renderer&) = delete;

    [[nodiscard]] Status init(const RendererConfig& config);
    [[nodiscard]] Result<FrameStats> render_world(const ecs::World& world,
                                                  const assets::AssetRegistry& assets);
    [[nodiscard]] Status readback_ldr_rgba8(std::vector<uint8_t>& out_rgba8,
                                            uint32_t& out_width,
                                            uint32_t& out_height);
    [[nodiscard]] Status readback_hdr_rgba32f(std::vector<float>& out_rgba32f,
                                              uint32_t& out_width,
                                              uint32_t& out_height);
    [[nodiscard]] Status readback_velocity_rg32f(std::vector<float>& out_rg32f,
                                                 uint32_t& out_width,
                                                 uint32_t& out_height);
    [[nodiscard]] Status dump_ppm(const std::filesystem::path& out_path);

    // P2 Rank 16 Floating-Origin Rebase Notification:
    // Shifts cached previous-frame entity model matrices, previous camera position, and
    // previous view-projection matrix by `local_shift` so TAA/Upscaler motion vectors exhibit
    // ZERO velocity spike or ghosting on the rebase frame!
    void notify_world_origin_rebased(Vec3 local_shift) noexcept;
    void notify_world_origin_rebased(const WorldOriginRebaseEvent& ev) noexcept;
    void set_world_origin(const WorldOriginState& origin) noexcept { world_origin_ = origin; }
    [[nodiscard]] const WorldOriginState& world_origin() const noexcept { return world_origin_; }

    // Explicitly waits for the last submitted frame and populates GPU timings & draw counts.
    // Never called inside render_world() so timed loops stay 100% non-stalling.
    [[nodiscard]] Status flush_and_readback_stats(FrameStats& out_stats);

    // Dynamic feature-toggle update (waits for GPU idle before rebuilding cached graphs)
    [[nodiscard]] Status set_config(const RendererConfig& config);

    // Rank 15 Particle & Ribbon GPU hooks
    void set_particle_step_params(uint32_t fixed_steps,
                                  float fixed_dt,
                                  Vec3 world_gravity,
                                  const particles::ParticleSystemCpu* cpu_particles = nullptr) noexcept;
    void trigger_particle_burst(ecs::Entity entity, uint32_t count, uint32_t substep_index = 0u);
    void reset_particles() noexcept;
    [[nodiscard]] const ParticleGpuStats& particle_gpu_stats() const noexcept {
        return particle_renderer_.gpu_stats();
    }

    // Rank 17 Terrain GPU hooks
    void reset_terrains() noexcept;
    [[nodiscard]] const TerrainGpuStats& terrain_gpu_stats() const noexcept {
        return terrain_renderer_.gpu_stats();
    }

    // Rank 23 Foliage GPU hooks & P2 Rank 17 Interactive Foliage Bending / Dynamic Water Surface update
    void reset_foliage() noexcept;
    void set_foliage_bend_stamps(std::span<const terrain::FoliageBendInteract> stamps);
    [[nodiscard]] Status update_dynamic_mesh_vertices(uint64_t mesh_asset_id,
                                                      const assets::MeshData& mesh);
    [[nodiscard]] const FoliageGpuStats& foliage_gpu_stats() const noexcept {
        return foliage_renderer_.gpu_stats();
    }

    // Rank 26 Geometry-Aware Dynamic Diffuse GI (Voxel-Card DDGI) hooks
    [[nodiscard]] Status set_ddgi_config(const DdgiVolumeConfig& cfg);
    void reset_ddgi() noexcept;
    [[nodiscard]] const DdgiGpuStats& ddgi_gpu_stats() const noexcept {
        return ddgi_renderer_.gpu_stats();
    }

    // Rank 27 Virtualized Geometry (Hierarchical Cluster DAG + VK_EXT_mesh_shader + Hi-Z) hooks
    void reset_virtual_geometry() noexcept;
    [[nodiscard]] const VGeoGpuStats& vgeo_gpu_stats() const noexcept {
        return vgeo_renderer_.gpu_stats();
    }

    // Rank 28 Virtual Texturing (Feedback-Driven Sparse-Page VT) hooks
    [[nodiscard]] Result<uint32_t> register_procedural_virtual_texture(
        uint64_t asset_id,
        const assets::ProceduralVirtualTextureSource& source,
        float uv_scale = 1.0f);
    [[nodiscard]] Result<uint32_t> register_stvt_virtual_texture(
        uint64_t asset_id,
        assets::VirtualTextureAsset asset,
        float uv_scale = 1.0f);
    void set_terrain_virtual_texture(uint64_t asset_id,
                                     float uv_scale = 1.0f,
                                     float blend_weight = 0.85f) noexcept;
    void reset_virtual_texturing() noexcept;
    [[nodiscard]] const VtGpuStats& vt_gpu_stats() const noexcept {
        return vt_renderer_.gpu_stats();
    }

    // Rank 29 Hardware Ray Tracing (VK_KHR_acceleration_structure + ray_query + ray_tracing_pipeline) hooks
    [[nodiscard]] const RtGpuStats& rt_gpu_stats() const noexcept {
        return rt_renderer_.gpu_stats();
    }
    [[nodiscard]] bool ray_tracing_active() const noexcept {
        return uses_nextgen_pbr() && pbr_nextgen_pipeline_ != VK_NULL_HANDLE &&
               config_.enable_ray_tracing && rt_renderer_.is_initialized();
    }
    // Updates an existing uploaded mesh's vertex slice in-place and schedules a dynamic BLAS UPDATE_KHR refit.
    [[nodiscard]] Status update_dynamic_mesh_vertices(uint64_t mesh_asset_id,
                                                      std::span<const assets::PackedVertex> vertices);

    // Rank 30 Temporal Upscaling (NativeTSR+RCAS / DLSS-NGX / FSR-Dynamic / Plugin) hooks
    void set_plugin_manager(const plugin::PluginManager* plugin_mgr) noexcept {
        plugin_mgr_ = plugin_mgr;
    }
    // Lets render_world() prepare newly streamed meshes on several threads. Must live until the next call; may be null.
    void set_job_system(JobSystem* jobs) noexcept { job_system_ = jobs; }
    [[nodiscard]] const UpscalerStats& upscaler_stats() const noexcept {
        return upscaler_manager_.stats();
    }
    [[nodiscard]] bool upscaling_active() const noexcept {
        return uses_nextgen_pbr() && pbr_nextgen_pipeline_ != VK_NULL_HANDLE &&
               config_.enable_upscaling && upscaler_manager_.is_initialized();
    }
    [[nodiscard]] uint32_t render_width() const noexcept { return render_width_; }
    [[nodiscard]] uint32_t render_height() const noexcept { return render_height_; }
    void reset_upscaler_history() noexcept { upscale_reset_pending_ = true; }
    [[nodiscard]] bool is_upscaler_reset_pending() const noexcept { return upscale_reset_pending_; }
    [[nodiscard]] Status reset_upscaler_circuit_breaker();

    // Rank 31 Advanced Cloth & Hair Simulation (XPBD CPU+GPU) hooks
    void set_cloth_hair_step_params(ClothHairStepParams params) noexcept {
        cloth_hair_step_params_ = std::move(params);
        has_explicit_cloth_hair_step_ = true;
    }
    void reset_cloth_hair() noexcept;
    [[nodiscard]] const ClothHairGpuStats& cloth_hair_gpu_stats() const noexcept {
        return cloth_hair_renderer_.gpu_stats();
    }
    [[nodiscard]] bool cloth_hair_active() const noexcept {
        return config_.enable_cloth_hair && cloth_hair_renderer_.is_initialized();
    }
    [[nodiscard]] Status readback_cloth_positions(ecs::Entity entity,
                                                  std::vector<Float3>& out_world_positions) {
        return cloth_hair_renderer_.readback_cloth_positions(entity, out_world_positions);
    }
    [[nodiscard]] Status readback_hair_guide_positions(ecs::Entity entity,
                                                       std::vector<Float3>& out_world_positions) {
        return cloth_hair_renderer_.readback_hair_guide_positions(entity, out_world_positions);
    }

    // Rank 32 Physical Sky-Atmosphere (Hillaire 2020 LUTs) & Volumetric Clouds hooks
    void reset_atmosphere_history() noexcept {
        if (atmosphere_renderer_.is_initialized()) {
            atmosphere_renderer_.reset_history();
        }
    }
    [[nodiscard]] const AtmosphereGpuStats& atmosphere_gpu_stats() const noexcept {
        return atmosphere_renderer_.gpu_stats();
    }
    [[nodiscard]] bool atmosphere_active() const noexcept {
        return (config_.enable_atmosphere || config_.enable_volumetric_clouds) &&
               atmosphere_renderer_.is_initialized();
    }

    // Rank 20 / Rank 11 P2 Visual Material Graph custom Vulkan pipeline cache, runtime param slots & safe fallback
    void set_shader_time(float time_sec) noexcept {
        shader_time_sec_ = std::isfinite(time_sec) ? time_sec : 0.0f;
    }
    [[nodiscard]] float shader_time() const noexcept { return shader_time_sec_; }
    [[nodiscard]] Status register_custom_material_spv(
        uint64_t material_id,
        std::span<const uint32_t> spv_words,
        bool alpha_blend = false,
        std::span<const CustomMaterialParamSlot> param_slots = {});
    [[nodiscard]] Status register_custom_material_fallback(
        uint64_t material_id,
        bool alpha_blend = false);
    // Rank 9 Non-blocking async shader/PSO prewarm & lazy encounter promotion
    [[nodiscard]] Status register_custom_material_source(CustomMaterialSourceDesc desc);
    [[nodiscard]] Result<rhi::PrewarmSubmitResult> submit_custom_material_async(
        CustomMaterialSourceDesc desc,
        rhi::PrewarmPriority priority = rhi::PrewarmPriority::High);
    uint32_t poll_async_pipeline_promotions();
    bool wait_for_prewarm(uint32_t timeout_ms = 0u);
    [[nodiscard]] size_t prewarm_pending_count() const noexcept;
    [[nodiscard]] bool is_custom_material_compiling(uint64_t material_id) const noexcept {
        auto it = custom_material_pipelines_.find(material_id);
        return it != custom_material_pipelines_.end() && it->second.is_compiling;
    }
    [[nodiscard]] bool is_custom_material_pbr_fallback(uint64_t material_id) const noexcept {
        auto it = custom_material_pipelines_.find(material_id);
        return it != custom_material_pipelines_.end() && it->second.is_pbr_fallback;
    }
    [[nodiscard]] rhi::PipelineHitchStats pipeline_hitch_stats() const;
    void set_hitch_threshold_ms(double threshold_ms) noexcept;
    void reset_hitch_stats() noexcept;
    [[nodiscard]] std::filesystem::path prewarm_cache_dir() const;
    void unregister_custom_material(uint64_t material_id) noexcept;
    void prune_custom_materials(std::span<const uint64_t> keep_ids) noexcept;
    void clear_custom_materials() noexcept;
    [[nodiscard]] bool has_custom_material(uint64_t material_id) const noexcept {
        return custom_material_pipelines_.contains(material_id);
    }
    [[nodiscard]] bool is_custom_material_fallback(uint64_t material_id) const noexcept {
        auto it = custom_material_pipelines_.find(material_id);
        return it != custom_material_pipelines_.end() && it->second.is_fallback;
    }
    [[nodiscard]] std::optional<rhi::ShaderComplexityStats> custom_material_complexity(
        uint64_t material_id) const noexcept {
        auto it = custom_material_pipelines_.find(material_id);
        if (it == custom_material_pipelines_.end()) {
            return std::nullopt;
        }
        return it->second.complexity;
    }
    [[nodiscard]] size_t custom_material_count() const noexcept {
        return custom_material_pipelines_.size();
    }
    [[nodiscard]] bool bindless_textures_active() const noexcept {
        return ctx_.is_initialized() && ctx_.has_bindless_textures();
    }

    // M2 skinning extension hooks
    void set_skinning_callback(SkinningCallback cb, void* user_data) noexcept;
    [[nodiscard]] Result<SkinnedTargetSlice> allocate_skinned_mesh_instance(
        uint64_t entity_packed,
        uint64_t base_mesh_asset_id,
        uint32_t vertex_count,
        const Float4* bounds_sphere_override = nullptr);

    // M3 / Rank 9 overlay extension hooks (ordered ascending by `order`; set_overlay_callback
    // remains 100% backward-compatible and registers at order = 100 above runtime HUDs at order = 0).
    void set_overlay_callback(OverlayCallback cb, void* user_data) noexcept;
    [[nodiscard]] uint32_t add_overlay_callback(OverlayCallback cb, void* user_data, int32_t order = 0);
    void remove_overlay_callback(uint32_t handle) noexcept;
    void clear_overlay_callbacks() noexcept;

    // Rank 16 Advanced Editor Debugging & Visualization hooks
    void set_debug_view_mode(rhi::DebugViewMode mode) noexcept {
        debug_view_mode_ = mode;
        if (alt_backend_) {
            alt_backend_->set_debug_view_mode(mode);
        }
    }
    [[nodiscard]] rhi::DebugViewMode debug_view_mode() const noexcept { return debug_view_mode_; }
    void set_alt_ui_overlay(const rhi::RhiUiOverlayData* overlay) noexcept {
        if (alt_backend_) {
            alt_backend_->set_ui_overlay(overlay);
        }
    }
    void set_cinematic_post_params(const rhi::CinematicPostParams& params) noexcept {
        cinematic_post_ = params;
        if (alt_backend_) {
            alt_backend_->set_cinematic_post_params(params);
        }
    }
    [[nodiscard]] const rhi::CinematicPostParams& cinematic_post_params() const noexcept {
        return cinematic_post_;
    }
    [[nodiscard]] bool has_hardware_wireframe() const noexcept {
        return pbr_wireframe_pipeline_ != VK_NULL_HANDLE;
    }
    void set_debug_lines(std::span<const rhi::DebugLineVertex> depth_verts,
                         std::span<const rhi::DebugLineVertex> xray_verts);
    void clear_debug_lines() noexcept {
        queued_debug_depth_verts_.clear();
        queued_debug_xray_verts_.clear();
    }
    [[nodiscard]] Status render_debug_lines(const OverlayRenderContext& ctx,
                                            std::span<const rhi::DebugLineVertex> depth_verts,
                                            std::span<const rhi::DebugLineVertex> xray_verts,
                                            uint32_t frame_slot);

    // Rank 3 / Rank 8 / Rank 13: GPU resource lifecycle — synchronous & fence-safe deferred eviction
    // across kMaxFramesInFlight = 2 with zero use-after-free / SyncVal hazards.
    uint32_t evict_unused_textures(const assets::AssetRegistry& assets);
    uint32_t evict_unused_meshes(const assets::AssetRegistry& assets);
    bool defer_evict_texture(uint64_t texture_asset_id);
    bool defer_evict_mesh(uint64_t mesh_asset_id);
    void defer_evict_asset(uint64_t asset_id, assets::AssetKind kind);
    uint32_t defer_evict_unused_textures(const assets::AssetRegistry& assets);
    uint32_t defer_evict_unused_meshes(const assets::AssetRegistry& assets);
    uint32_t flush_deferred_evictions(bool wait_all = false);
    [[nodiscard]] size_t pending_deferred_eviction_count() const noexcept;
    [[nodiscard]] uint64_t gpu_asset_memory_bytes() const noexcept;
    void sync_residency_gpu_usage(assets::AssetRegistry& assets) const;
    bool invalidate_texture(uint64_t texture_asset_id);
    bool invalidate_mesh(uint64_t mesh_asset_id);
    [[nodiscard]] size_t uploaded_texture_count() const noexcept { return asset_to_bindless_slot_.size(); }
    [[nodiscard]] size_t uploaded_mesh_count() const noexcept { return asset_to_gpu_mesh_.size(); }
    [[nodiscard]] std::optional<uint32_t> texture_bindless_slot(uint64_t texture_asset_id) const noexcept;
    [[nodiscard]] VkFormat texture_gpu_format(uint64_t texture_asset_id) const noexcept;

    [[nodiscard]] rhi::VramStats vram_stats() const;
    [[nodiscard]] uint32_t gpu_slab_count() const noexcept;
    [[nodiscard]] double gpu_fragmentation_pct() const noexcept;
    [[nodiscard]] uint32_t descriptor_pool_count() const noexcept;
    [[nodiscard]] core::MemoryDebugSnapshot capture_memory_snapshot(
        const assets::AssetRegistry* assets = nullptr,
        std::string_view label = {}) const;

    // Rank 10 Integrated CPU/GPU Frame Debugger (opt-in, zero hot-path overhead when unarmed)
    void request_frame_debug_capture(const core::FrameDebugCaptureOptions& opts = {});
    [[nodiscard]] bool is_frame_debug_capture_armed() const noexcept {
        return frame_debug_capture_armed_;
    }
    [[nodiscard]] bool has_captured_frame_debug() const noexcept {
        return has_pending_frame_debug_capture_;
    }
    [[nodiscard]] Status finalize_frame_debug_capture(
        core::FrameDebugCapture& out,
        const assets::AssetRegistry* assets = nullptr);
    [[nodiscard]] Status readback_attachment_preview_rgba8(
        std::string_view attachment_name,
        uint32_t max_dim,
        std::vector<uint8_t>& out_rgba8,
        uint32_t& out_width,
        uint32_t& out_height);

    [[nodiscard]] rhi::HardwareFeatureReport hardware_feature_report() const;
    [[nodiscard]] bool vt_fallback_active() const noexcept { return vt_fallback_active_; }
    [[nodiscard]] const std::string& vt_status_reason() const noexcept { return vt_status_reason_; }
    [[nodiscard]] bool rt_fallback_active() const noexcept { return rt_fallback_active_; }
    [[nodiscard]] const std::string& rt_status_reason() const noexcept { return rt_status_reason_; }
    [[nodiscard]] bool swapchain_hdr_supported() const noexcept { return swapchain_hdr_supported_; }
    [[nodiscard]] bool swapchain_hdr_active() const noexcept { return swapchain_hdr_active_; }
    void shutdown() noexcept;

    [[nodiscard]] bool is_initialized() const noexcept { return initialized_; }
    [[nodiscard]] const RendererConfig& config() const noexcept { return config_; }
    [[nodiscard]] rhi::RhiBackendKind active_backend() const noexcept { return active_backend_; }
    [[nodiscard]] std::string_view active_backend_name() const noexcept { return rhi::to_string(active_backend_); }
    [[nodiscard]] const rhi::IRhiDevice* active_rhi_device() const noexcept { return alt_backend_.get(); }
    [[nodiscard]] const rhi::VkContext& context() const noexcept { return ctx_; }
    [[nodiscard]] rhi::VkContext& context() noexcept { return ctx_; }
    [[nodiscard]] const rhi::PipelineCacheStats& pipeline_cache_stats() const noexcept {
        return ctx_.pipeline_cache_stats();
    }
    [[nodiscard]] uint64_t frame_index() const noexcept { return frame_index_; }
    [[nodiscard]] const FrameStats& last_frame_stats() const noexcept { return last_stats_; }
    [[nodiscard]] const std::filesystem::path& resolved_shader_dir() const noexcept {
        return resolved_shader_dir_;
    }
    [[nodiscard]] rhi::ShaderSearchSource resolved_shader_source() const noexcept {
        return resolved_shader_source_;
    }
    [[nodiscard]] uint32_t external_shaders_loaded() const noexcept {
        return external_shaders_loaded_;
    }
    [[nodiscard]] uint64_t last_render_graph_alias_savings_bytes() const noexcept {
        return last_alias_savings_bytes_;
    }
    [[nodiscard]] uint64_t last_render_graph_aliased_bytes() const noexcept {
        return last_aliased_bytes_;
    }
    [[nodiscard]] uint64_t last_render_graph_unaliased_bytes() const noexcept {
        return last_unaliased_bytes_;
    }

private:
    struct DirectDrawItem {
        uint32_t inst_idx = 0;
        uint32_t index_count = 0;
        uint32_t first_index = 0;
        int32_t vertex_offset = 0;
        uint64_t custom_material_id = 0;
        bool cast_shadows = true;
        Float4 world_sphere{0.0f, 0.0f, 0.0f, 1.0f};
    };

    struct CustomMaterialPipelineEntry {
        VkPipeline pipeline = VK_NULL_HANDLE;
        uint64_t spv_hash = 0;
        uint64_t content_hash = 0;
        uint64_t generation = 0;
        bool alpha_blend = false;
        bool is_fallback = false;     // diagnostic magenta/black error fallback
        bool is_pbr_fallback = false; // pre-warmed PBR fallback while async compile is in flight
        bool is_compiling = false;
        rhi::ShaderComplexityStats complexity{};
        std::vector<CustomMaterialParamSlot> parameter_slots;
    };

    struct DeferredPipelineEviction {
        VkPipeline pipeline = VK_NULL_HANDLE;
        uint64_t retire_at_frame = 0ULL;
    };

    struct FrameResources {
        static constexpr uint32_t kMaxTimestampQueries = 64u;
        VkCommandPool cmd_pool = VK_NULL_HANDLE;
        VkCommandBuffer cmd = VK_NULL_HANDLE;
        VkFence in_flight_fence = VK_NULL_HANDLE;
        VkSemaphore image_available_sem = VK_NULL_HANDLE;
        VkSemaphore render_finished_sem = VK_NULL_HANDLE;
        VkQueryPool timestamp_pool = VK_NULL_HANDLE;
        uint32_t slot_index = 0;
        bool descriptors_dirty = false;
        bool query_submitted = false;
        bool timestamps_read_back = false;
        uint64_t submitted_pass_ts_mask = 0ULL;
        uint64_t submitted_cpu_start_ns = 0u;
        uint64_t submitted_frame_index = 0u;
        uint32_t submitted_instances = 0;
        uint32_t submitted_opaque_instances = 0;
        uint32_t submitted_custom_draws = 0;
        uint32_t submitted_nextgen_mask = 0;
        rhi::DebugViewMode submitted_debug_view_mode = rhi::DebugViewMode::Lit;
        bool submitted_sun_cast_shadows = true;
        bool submitted_csm_active = false;
        Mat4 submitted_light_vp{Mat4::identity()};
        Mat4 submitted_jittered_vp{Mat4::identity()};
        std::array<Mat4, kMaxCascades> submitted_csm_vp{};
        std::array<Frustum, kMaxCascades> submitted_csm_frustums{};
        std::vector<LocalShadowSlotDesc> submitted_local_shadows;
        std::vector<DirectDrawItem> submitted_shadow_draws;
        std::vector<DirectDrawItem> submitted_prepass_draws;
        std::vector<DirectDrawItem> submitted_vgeo_shadow_draws;
        std::vector<DirectDrawItem> submitted_custom_opaque_draws;
        std::vector<DirectDrawItem> submitted_transparent_draws;
        UpscalerDispatchDesc submitted_upscale_dispatch{};

        rhi::GpuBuffer ubo_buf{};
        rhi::GpuBuffer lighting_ubo_buf{};
        rhi::GpuBuffer light_buf{};
        rhi::GpuBuffer cluster_header_buf{};
        rhi::GpuBuffer cluster_index_buf{};
        rhi::GpuBuffer instance_buf{};
        rhi::GpuBuffer prev_instance_buf{};
        rhi::GpuBuffer material_buf{};
        rhi::GpuBuffer material_param_buf{};
        rhi::GpuBuffer main_indirect_buf{};
        rhi::GpuBuffer main_visible_buf{};
        rhi::GpuBuffer shadow_indirect_buf{};
        rhi::GpuBuffer shadow_visible_buf{};
        rhi::GpuBuffer count_buf{};
        rhi::GpuBuffer count_readback_buf{};
        rhi::GpuBuffer skinned_desc_staging_buf{};
        rhi::GpuBuffer debug_line_vtx_buf{};

        uint32_t instance_capacity = 0;
        uint32_t prev_instance_capacity = 0;
        uint32_t material_capacity = 0;
        uint32_t material_param_capacity = 0;
        uint32_t draw_cmd_capacity = 0;
        uint32_t skinned_desc_capacity = 0;
        size_t debug_line_vtx_capacity = 0u;

        VkDescriptorSet cull_set = VK_NULL_HANDLE;
        VkDescriptorSet meshlet_cull_set = VK_NULL_HANDLE;
        VkDescriptorSet light_cluster_set = VK_NULL_HANDLE;
        VkDescriptorSet shadow_set = VK_NULL_HANDLE;
        VkDescriptorSet pbr_set = VK_NULL_HANDLE;
        VkDescriptorSet pbr_nextgen_set = VK_NULL_HANDLE;
        VkDescriptorSet gi_set = VK_NULL_HANDLE;
        VkDescriptorSet ssao_set = VK_NULL_HANDLE;
        VkDescriptorSet ssao_blur_set = VK_NULL_HANDLE;
        VkDescriptorSet ssr_set = VK_NULL_HANDLE;
        VkDescriptorSet taa_set = VK_NULL_HANDLE;
        std::array<VkDescriptorSet, kBloomMips> bloom_down_sets{};
        std::array<VkDescriptorSet, kBloomMips - 1> bloom_up_sets{};
        VkDescriptorSet tonemap_set = VK_NULL_HANDLE;

        // Cached compiled RenderGraph for this frame-in-flight slot
        RenderGraph graph{};
        uint64_t graph_signature = 0;
        RGImageHandle rg_shadow{};
        RGImageHandle rg_csm_shadow{};
        RGImageHandle rg_local_shadow_atlas{};
        RGImageHandle rg_hdr{};
        RGImageHandle rg_depth{};
        RGImageHandle rg_ldr{};
        RGImageHandle rg_velocity{};
        RGImageHandle rg_normal_roughness{};
        RGImageHandle rg_reactive_mask{};
        RGImageHandle rg_transparency_mask{};
        RGImageHandle rg_exposure{};
        RGImageHandle rg_gi_probes{};
        RGImageHandle rg_ddgi_irradiance{};
        RGImageHandle rg_ddgi_visibility{};
        RGImageHandle rg_ddgi_probe_data{};
        RGImageHandle rg_hiz{};
        RGBufferHandle rg_vgeo_counters{};
        RGImageHandle rg_vt_atlas{};
        RGImageHandle rg_vt_page_table{};
        RGImageHandle rg_vt_feedback{};
        RGBufferHandle rg_rt_inst_descs{};
        RGImageHandle rg_rt_prepass_depth{};
        RGImageHandle rg_rt_shadow_raw{};
        RGImageHandle rg_rt_shadow_ping{};
        RGImageHandle rg_rt_shadow_denoised{};
        RGImageHandle rg_rt_refl_raw{};
        RGImageHandle rg_rt_refl_ping{};
        RGImageHandle rg_taa_history_read{};
        RGImageHandle rg_taa_history_write{};
        RGImageHandle rg_ssao_raw{};
        RGImageHandle rg_ssao_blur{};
        RGImageHandle rg_hdr_lit{};
        RGImageHandle rg_atmo_hdr{};
        RGImageHandle rg_taa_out{};
        RGImageHandle rg_upscaled_hdr{};
        RGBufferHandle rg_main_ind{};
        RGBufferHandle rg_main_vis{};
        RGBufferHandle rg_shadow_ind{};
        RGBufferHandle rg_shadow_vis{};
        RGBufferHandle rg_counts{};
        RGBufferHandle rg_cluster_headers{};
        RGBufferHandle rg_cluster_indices{};
        RGBufferHandle rg_particle_pool{};
        std::array<RGImageHandle, kBloomMips> rg_bloom_down{};
        std::array<RGImageHandle, kBloomMips - 1> rg_bloom_up{};
    };

    [[nodiscard]] bool uses_nextgen_pbr() const noexcept {
        return config_.enable_bindless_textures || config_.enable_gi || config_.enable_ddgi ||
               config_.enable_virtual_geometry || config_.enable_virtual_texturing ||
               config_.enable_ray_tracing || config_.enable_upscaling ||
               config_.enable_ssr || config_.enable_ssao ||
               config_.enable_taa || config_.enable_advanced_lighting ||
               !custom_material_pipelines_.empty();
    }

    void update_internal_resolution() noexcept;
    [[nodiscard]] Status sync_ddgi_renderer_state();
    [[nodiscard]] Status sync_vgeo_renderer_state();
    [[nodiscard]] Status sync_vt_renderer_state();
    [[nodiscard]] Status sync_rt_renderer_state();
    [[nodiscard]] Status sync_upscaler_state();
    [[nodiscard]] Status sync_cloth_hair_state();
    [[nodiscard]] Status sync_atmosphere_state();

    [[nodiscard]] uint64_t compute_graph_signature() const noexcept;
    [[nodiscard]] Status ensure_nextgen_targets(uint32_t width, uint32_t height);
    void destroy_nextgen_targets() noexcept;
    [[nodiscard]] Status generate_ibl_maps(Vec3 sun_dir, float sun_intensity, Float3 ambient_color);

    [[nodiscard]] Status rebuild_frame_graph(FrameResources& fr, uint32_t slot);

    [[nodiscard]] Status create_render_targets(uint32_t render_w,
                                               uint32_t render_h,
                                               uint32_t display_w,
                                               uint32_t display_h);
    void destroy_render_targets() noexcept;

    [[nodiscard]] Status create_default_textures();
    void destroy_textures() noexcept;

    [[nodiscard]] Status create_swapchain(uint32_t width, uint32_t height);
    void destroy_swapchain() noexcept;

    [[nodiscard]] Status create_pipelines();
    void destroy_pipelines() noexcept;
    [[nodiscard]] Status ensure_custom_error_fallback_pipelines();
    [[nodiscard]] Status ensure_debug_line_pipelines(VkFormat color_format, VkFormat depth_format);
    [[nodiscard]] Status ensure_debug_line_buffer(FrameResources& fr, size_t min_vertices);

    [[nodiscard]] Status create_frame_resources();
    void destroy_frame_resources() noexcept;

    [[nodiscard]] Status ensure_frame_capacity(FrameResources& fr,
                                               uint32_t min_instances,
                                               uint32_t min_materials,
                                               uint32_t min_draw_cmds,
                                               uint32_t min_prev_instances = 64u,
                                               uint32_t min_material_param_slots = 64u);
    void write_frame_descriptors(FrameResources& fr);
    void write_frame_postprocess_descriptors(FrameResources& fr);
    void write_timestamp(VkCommandBuffer cmd,
                         VkPipelineStageFlagBits stage,
                         VkQueryPool pool,
                         uint32_t query) const noexcept;
    void readback_slot_timestamps(FrameResources& fr, bool wait_for_results) noexcept;

    [[nodiscard]] Status sync_mesh_pool(const assets::AssetRegistry& assets, uint32_t min_skinned_verts);
    [[nodiscard]] Status sync_texture_pool(const assets::AssetRegistry& assets);
    [[nodiscard]] Status ensure_mesh_buffers(size_t vertex_count,
                                             size_t index_count,
                                             size_t mesh_desc_count,
                                             size_t meshlet_count);
    void compact_and_shrink_mesh_pool(bool wait_all);
    [[nodiscard]] uint64_t compute_mesh_gpu_bytes(uint32_t gpu_id) const noexcept;

    [[nodiscard]] static bool is_owned_custom_pipeline(const CustomMaterialPipelineEntry& entry) noexcept {
        return !entry.is_fallback && !entry.is_pbr_fallback && entry.pipeline != VK_NULL_HANDLE;
    }
    void defer_destroy_pipeline(VkPipeline pipe) noexcept;
    void init_prewarm_subsystem();
    void dispatch_encountered_material_sources(const ecs::World& world);

    [[nodiscard]] VkShaderModule create_shader_module(const uint32_t* code, size_t size_bytes);
    [[nodiscard]] VkShaderModule create_shader_module_named(std::string_view spv_filename,
                                                            const uint32_t* embedded_code,
                                                            size_t embedded_size_bytes);

    RendererConfig config_{};
    std::filesystem::path resolved_shader_dir_;
    rhi::ShaderSearchSource resolved_shader_source_ = rhi::ShaderSearchSource::None;
    uint32_t external_shaders_loaded_ = 0u;
    rhi::RhiBackendKind active_backend_ = rhi::RhiBackendKind::Vulkan;
    std::unique_ptr<rhi::IRhiDevice> alt_backend_;
    rhi::VkContext ctx_{};
    VkSurfaceKHR surface_ = VK_NULL_HANDLE;
    VkSwapchainKHR swapchain_ = VK_NULL_HANDLE;
    VkFormat swapchain_format_ = VK_FORMAT_B8G8R8A8_UNORM;
    VkColorSpaceKHR swapchain_color_space_ = VK_COLOR_SPACE_SRGB_NONLINEAR_KHR;
    bool swapchain_hdr_supported_ = false;
    bool swapchain_hdr_active_ = false;
    std::string swapchain_hdr_path_ = "headless_offscreen_ldr";
    std::string hdr_status_reason_;
    VkExtent2D swapchain_extent_{0, 0};
    std::vector<VkImage> swapchain_images_;
    std::vector<VkImageView> swapchain_views_;
    std::vector<VkImageLayout> swapchain_layouts_;

    // Persistent render targets
    rhi::GpuImage shadow_img_{};
    rhi::GpuImage hdr_img_{};
    rhi::GpuImage depth_img_{};
    rhi::GpuImage ldr_img_{};
    rhi::GpuImage reactive_mask_img_{};
    rhi::GpuImage transparency_mask_img_{};
    rhi::GpuImage exposure_img_{};
    RenderGraph::RGImageState shadow_state_{};
    RenderGraph::RGImageState hdr_state_{};
    RenderGraph::RGImageState depth_state_{};
    RenderGraph::RGImageState ldr_state_{};
    RenderGraph::RGImageState reactive_mask_state_{};
    RenderGraph::RGImageState transparency_mask_state_{};
    RenderGraph::RGImageState exposure_state_{};

    // Next-Gen persistent render targets (allocated only when Next-Gen is active)
    rhi::GpuImage velocity_img_{};
    rhi::GpuImage normal_roughness_img_{};
    RenderGraph::RGImageState velocity_state_{};
    RenderGraph::RGImageState normal_roughness_state_{};
    std::array<rhi::GpuImage, kMaxFramesInFlight> taa_history_imgs_{};
    std::array<rhi::GpuImage, kMaxFramesInFlight> gi_probe_imgs_{};
    std::array<RenderGraph::RGImageState, kMaxFramesInFlight> taa_history_states_{};
    std::array<RenderGraph::RGImageState, kMaxFramesInFlight> gi_probe_states_{};

    // Rank 11 CSM, Local Shadow Atlas & Procedural Split-Sum IBL targets
    rhi::GpuImage csm_shadow_img_{};
    std::array<VkImageView, kMaxCascades> csm_layer_views_{};
    rhi::GpuImage local_shadow_atlas_img_{};
    rhi::GpuImage ibl_brdf_lut_img_{};
    rhi::GpuImage ibl_irradiance_img_{};
    rhi::GpuImage ibl_prefilter_img_{};
    RenderGraph::RGImageState csm_shadow_state_{};
    RenderGraph::RGImageState local_shadow_atlas_state_{};
    bool ibl_generated_ = false;
    Float4 ibl_last_sun_dir_int_{0.0f, 0.0f, 0.0f, -1.0f};
    Float3 ibl_last_ambient_{-1.0f, -1.0f, -1.0f};
    bool nextgen_targets_ready_ = false;

    // Default reserved textures (slots 0..3) + bindless texture pool
    struct BindlessTextureSlot {
        rhi::GpuImage image{};
        uint64_t asset_id = 0;
        bool occupied = false;
    };
    struct DeferredTextureEviction {
        rhi::GpuImage image{};
        uint32_t bindless_slot = 0u;
        uint64_t retire_at_frame = 0ULL;
    };
    struct DeferredBufferEviction {
        rhi::GpuBuffer buffer{};
        uint64_t retire_at_frame = 0ULL;
    };
    struct DeferredMeshEviction {
        uint64_t asset_id = 0ULL;
        uint32_t gpu_id = 0u;
        uint64_t retire_at_frame = 0ULL;
    };
    rhi::GpuImage default_white_img_{};
    rhi::GpuImage default_normal_img_{};
    rhi::GpuImage default_orm_img_{};
    rhi::GpuImage default_black_img_{};
    rhi::GpuImage default_black_3d_img_{};
    rhi::GpuImage default_white_2d_array_img_{};
    rhi::GpuImage default_black_cube_img_{};
    rhi::GpuImage default_vt_page_table_img_{};
    rhi::GpuImage default_vt_feedback_img_{};
    std::vector<BindlessTextureSlot> bindless_slots_;
    std::vector<uint32_t> free_bindless_slots_;
    std::unordered_map<uint64_t, uint32_t> asset_to_bindless_slot_;
    std::vector<DeferredTextureEviction> deferred_texture_evictions_;
    std::vector<DeferredBufferEviction> deferred_buffer_evictions_;
    std::vector<DeferredMeshEviction> deferred_mesh_evictions_;
    std::vector<DeferredPipelineEviction> deferred_pipeline_evictions_;
    uint32_t uncompacted_dead_mesh_count_ = 0u;
    uint64_t frame_streaming_upload_bytes_ = 0ULL;
    uint32_t frame_streaming_pending_uploads_ = 0u;
    uint64_t mesh_compactions_total_ = 0ULL;
    uint32_t max_tex_slots_ = kFallbackTextureSlots;
    uint32_t next_bindless_slot_ = 4;

    VkSampler linear_sampler_ = VK_NULL_HANDLE;
    VkSampler shadow_sampler_ = VK_NULL_HANDLE;
    VkSampler tex_sampler_ = VK_NULL_HANDLE;
    VkSampler depth_sampler_ = VK_NULL_HANDLE;
    VkSampler ibl_sampler_ = VK_NULL_HANDLE;

    // Unified global mesh pool (+ optional meshlet/LOD buffers + per-slot dynamic skinning tail)
    std::unordered_map<uint64_t, uint32_t> asset_to_gpu_mesh_;
    std::vector<assets::PackedVertex> cpu_vertices_;
    std::vector<uint32_t> cpu_indices_;
    std::vector<GpuMeshDesc> cpu_mesh_descs_;
    std::vector<uint32_t> cpu_mesh_vertex_counts_;
    std::vector<GpuMeshLodDesc> cpu_mesh_lod_descs_;
    std::vector<assets::MeshletDesc> cpu_meshlets_;
    rhi::GpuBuffer vertex_buf_{};
    uint64_t vertex_buf_generation_ = 1ULL;
    rhi::GpuBuffer index_buf_{};
    rhi::GpuBuffer mesh_desc_buf_{};
    rhi::GpuBuffer mesh_lod_buf_{};
    rhi::GpuBuffer meshlet_buf_{};
    size_t gpu_vertex_capacity_ = 0;
    size_t gpu_index_capacity_ = 0;
    size_t gpu_mesh_desc_capacity_ = 0;
    size_t gpu_meshlet_capacity_ = 0;
    size_t uploaded_vertices_ = 0;
    size_t uploaded_indices_ = 0;
    size_t uploaded_mesh_descs_ = 0;
    size_t uploaded_mesh_lods_ = 0;
    size_t uploaded_meshlets_ = 0;
    std::vector<bool> mesh_has_meshlets_;

    // Dynamic skinning slice allocator state
    uint32_t skinned_slot_vertex_cap_ = 0;
    uint32_t active_skinning_slot_ = 0;
    uint32_t active_skinning_vtx_cursor_ = 0;
    uint32_t active_skinning_desc_cursor_ = 0;
    std::unordered_map<uint64_t, uint32_t> skinned_entity_mesh_override_;

    // Descriptor layouts, pool, pipeline layouts & pipelines
    VkDescriptorPool desc_pool_ = VK_NULL_HANDLE;
    VkDescriptorSetLayout cull_set_layout_ = VK_NULL_HANDLE;
    VkDescriptorSetLayout meshlet_cull_set_layout_ = VK_NULL_HANDLE;
    VkDescriptorSetLayout light_cluster_set_layout_ = VK_NULL_HANDLE;
    VkDescriptorSetLayout ibl_prefilter_set_layout_ = VK_NULL_HANDLE;
    VkDescriptorSetLayout shadow_set_layout_ = VK_NULL_HANDLE;
    VkDescriptorSetLayout pbr_set_layout_ = VK_NULL_HANDLE;
    VkDescriptorSetLayout pbr_nextgen_set_layout_ = VK_NULL_HANDLE;
    VkDescriptorSetLayout bindless_set_layout_ = VK_NULL_HANDLE;
    VkDescriptorSetLayout gi_set_layout_ = VK_NULL_HANDLE;
    VkDescriptorSetLayout ssao_set_layout_ = VK_NULL_HANDLE;
    VkDescriptorSetLayout ssao_blur_set_layout_ = VK_NULL_HANDLE;
    VkDescriptorSetLayout ssr_set_layout_ = VK_NULL_HANDLE;
    VkDescriptorSetLayout taa_set_layout_ = VK_NULL_HANDLE;
    VkDescriptorSetLayout bloom_down_set_layout_ = VK_NULL_HANDLE;
    VkDescriptorSetLayout bloom_up_set_layout_ = VK_NULL_HANDLE;
    VkDescriptorSetLayout tonemap_set_layout_ = VK_NULL_HANDLE;

    VkDescriptorSet bindless_tex_set_ = VK_NULL_HANDLE;

    VkPipelineLayout cull_pipe_layout_ = VK_NULL_HANDLE;
    VkPipelineLayout meshlet_cull_pipe_layout_ = VK_NULL_HANDLE;
    VkPipelineLayout light_cluster_pipe_layout_ = VK_NULL_HANDLE;
    VkPipelineLayout ibl_prefilter_pipe_layout_ = VK_NULL_HANDLE;
    VkPipelineLayout shadow_pipe_layout_ = VK_NULL_HANDLE;
    VkPipelineLayout shadow_matrix_pipe_layout_ = VK_NULL_HANDLE;
    VkPipelineLayout pbr_pipe_layout_ = VK_NULL_HANDLE;
    VkPipelineLayout pbr_nextgen_pipe_layout_ = VK_NULL_HANDLE;
    VkPipelineLayout gi_pipe_layout_ = VK_NULL_HANDLE;
    VkPipelineLayout ssao_pipe_layout_ = VK_NULL_HANDLE;
    VkPipelineLayout ssao_blur_pipe_layout_ = VK_NULL_HANDLE;
    VkPipelineLayout ssr_pipe_layout_ = VK_NULL_HANDLE;
    VkPipelineLayout taa_pipe_layout_ = VK_NULL_HANDLE;
    VkPipelineLayout bloom_down_pipe_layout_ = VK_NULL_HANDLE;
    VkPipelineLayout bloom_up_pipe_layout_ = VK_NULL_HANDLE;
    VkPipelineLayout tonemap_pipe_layout_ = VK_NULL_HANDLE;
    VkPipelineLayout debug_line_pipe_layout_ = VK_NULL_HANDLE;

    VkPipeline cull_pipeline_ = VK_NULL_HANDLE;
    VkPipeline meshlet_cull_pipeline_ = VK_NULL_HANDLE;
    VkPipeline light_cluster_pipeline_ = VK_NULL_HANDLE;
    VkPipeline ibl_prefilter_pipeline_ = VK_NULL_HANDLE;
    VkPipeline shadow_pipeline_ = VK_NULL_HANDLE;
    VkPipeline shadow_matrix_pipeline_ = VK_NULL_HANDLE;
    VkPipeline pbr_pipeline_ = VK_NULL_HANDLE;
    VkPipeline pbr_wireframe_pipeline_ = VK_NULL_HANDLE;
    VkPipeline pbr_overdraw_pipeline_ = VK_NULL_HANDLE;
    VkPipeline pbr_nextgen_pipeline_ = VK_NULL_HANDLE;
    VkPipeline pbr_nextgen_wireframe_pipeline_ = VK_NULL_HANDLE;
    VkPipeline pbr_nextgen_overdraw_pipeline_ = VK_NULL_HANDLE;
    VkPipeline pbr_custom_debug_pipeline_ = VK_NULL_HANDLE;
    VkPipeline pbr_custom_wireframe_pipeline_ = VK_NULL_HANDLE;
    VkPipeline pbr_custom_overdraw_pipeline_ = VK_NULL_HANDLE;
    VkPipeline pbr_transparent_pipeline_ = VK_NULL_HANDLE;
    VkPipeline pbr_transparent_wireframe_pipeline_ = VK_NULL_HANDLE;
    VkPipeline pbr_transparent_overdraw_pipeline_ = VK_NULL_HANDLE;
    VkPipeline debug_line_depth_pipeline_ = VK_NULL_HANDLE;
    VkPipeline debug_line_xray_pipeline_ = VK_NULL_HANDLE;
    VkFormat debug_line_color_fmt_ = VK_FORMAT_UNDEFINED;
    VkFormat debug_line_depth_fmt_ = VK_FORMAT_UNDEFINED;
    rhi::DebugViewMode debug_view_mode_ = rhi::DebugViewMode::Lit;
    std::vector<rhi::DebugLineVertex> queued_debug_depth_verts_;
    std::vector<rhi::DebugLineVertex> queued_debug_xray_verts_;
    std::unordered_map<uint64_t, CustomMaterialPipelineEntry> custom_material_pipelines_;
    std::unordered_map<uint64_t, CustomMaterialSourceDesc> pending_custom_material_sources_;
    std::vector<uint32_t> cached_custom_vert_spv_;
    // Declared in strict destruction order: prewarm_queue_ joins workers BEFORE prewarm_cache_ is destroyed.
    rhi::PersistentPrewarmCache prewarm_cache_{};
    rhi::FrameHitchTracker hitch_tracker_{};
    rhi::PipelinePrewarmQueue prewarm_queue_{};
    uint64_t core_cache_hits_ = 0ULL;
    uint64_t core_cache_misses_ = 0ULL;
    uint64_t core_cache_invalidations_ = 0ULL;
    uint64_t core_cache_quarantined_ = 0ULL;
    uint64_t fallback_draws_while_compiling_ = 0ULL;
    uint64_t promoted_pipelines_ = 0ULL;
    uint64_t deferred_pipelines_destroyed_ = 0ULL;
    VkPipeline custom_error_opaque_pipeline_ = VK_NULL_HANDLE;
    VkPipeline custom_error_blend_pipeline_ = VK_NULL_HANDLE;
    float baseline_pbr_complexity_heat_ = 0.36f;
    float shader_time_sec_ = 0.0f;
    VkPipeline gi_pipeline_ = VK_NULL_HANDLE;
    VkPipeline ssao_pipeline_ = VK_NULL_HANDLE;
    VkPipeline ssao_blur_pipeline_ = VK_NULL_HANDLE;
    VkPipeline ssr_pipeline_ = VK_NULL_HANDLE;
    VkPipeline taa_pipeline_ = VK_NULL_HANDLE;
    VkPipeline bloom_down_pipeline_ = VK_NULL_HANDLE;
    VkPipeline bloom_up_pipeline_ = VK_NULL_HANDLE;
    VkPipeline tonemap_pipeline_ = VK_NULL_HANDLE;

    std::array<FrameResources, kMaxFramesInFlight> frames_{};

    struct PrevEntityModelSlot {
        uint64_t last_seen_frame = 0u;
        uint32_t generation = 0u;
        float model_rows[12]{};
    };

    // Reusable per-frame CPU staging vectors (avoid heap churn in steady state)
    std::vector<GpuInstanceData> cpu_instances_;
    std::vector<GpuPrevTransform> cpu_prev_instances_;
    std::vector<GpuMaterialData> cpu_materials_;
    std::vector<Float4> cpu_material_params_;
    FrameLightingExtract lighting_extract_{};
    std::vector<PrevEntityModelSlot> prev_entity_model_slots_;
    uint64_t prev_model_tracking_frame_ = 1u;
    uint64_t synced_mesh_registry_id_ = 0u;
    uint64_t synced_mesh_revision_ = 0u;
    bool synced_meshlets_enabled_ = false;
    bool synced_vgeo_enabled_ = false;
    uint64_t synced_tex_registry_id_ = 0u;
    uint64_t synced_tex_revision_ = 0u;
    Mat4 prev_view_proj_{Mat4::identity()};
    Mat4 prev_proj_{Mat4::identity()};
    bool has_prev_frame_ = false;
    bool prev_frame_was_camera_relative_ = false;
    WorldOriginState world_origin_{};
    WorldCoord3 prev_cam_world_{0.0, 0.0, 0.0};

    struct OverlayEntry {
        uint32_t handle = 0;
        int32_t order = 0;
        OverlayCallback cb = nullptr;
        void* user_data = nullptr;
    };

    SkinningCallback skinning_cb_ = nullptr;
    void* skinning_user_data_ = nullptr;
    std::vector<OverlayEntry> overlay_callbacks_;
    uint32_t next_overlay_handle_ = 1u;
    uint32_t legacy_overlay_handle_ = 0u;

    ParticleRenderer particle_renderer_{};
    TerrainRenderer terrain_renderer_{};
    FoliageRenderer foliage_renderer_{};
    DdgiRenderer ddgi_renderer_{};
    VirtualGeometryRenderer vgeo_renderer_{};
    VirtualTextureRenderer vt_renderer_{};
    RayTracingRenderer rt_renderer_{};
    UpscalerManager upscaler_manager_{};
    Status last_upscale_record_status_{};
    ClothHairRenderer cloth_hair_renderer_{};
    AtmosphereRenderer atmosphere_renderer_{};
    ClothHairStepParams cloth_hair_step_params_{};
    bool has_explicit_cloth_hair_step_ = false;
    const plugin::PluginManager* plugin_mgr_ = nullptr;
    JobSystem* job_system_ = nullptr;
    uint32_t render_width_ = 1280u;
    uint32_t render_height_ = 720u;
    float upscale_mip_lod_bias_ = 0.0f;
    uint32_t upscale_jitter_phases_ = 16u;
    Float2 prev_jitter_px_{0.0f, 0.0f};
    Vec3 prev_cam_pos_{0.0f, 0.0f, 0.0f};
    Vec3 prev_cam_fwd_{0.0f, 0.0f, -1.0f};
    Vec3 prev_cam_up_{0.0f, 1.0f, 0.0f};
    float prev_cam_fov_deg_ = 60.0f;
    bool upscale_reset_pending_ = true;
    rhi::GpuBuffer dummy_ddgi_ubo_buf_{};
    rhi::GpuBuffer dummy_vt_ubo_buf_{};
    RenderGraph::RGImageState ddgi_irradiance_state_{};
    RenderGraph::RGImageState ddgi_visibility_state_{};
    RenderGraph::RGImageState ddgi_probe_data_state_{};
    RenderGraph::RGImageState hiz_state_{};
    RenderGraph::RGImageState vt_atlas_state_{};
    RenderGraph::RGImageState vt_page_table_state_{};
    RenderGraph::RGImageState vt_feedback_state_{};
    std::vector<VGeoSubmittedInstance> cpu_vgeo_submitted_;
    bool has_explicit_particle_step_ = false;
    uint32_t particle_step_ticks_ = 1u;
    float particle_step_dt_ = 1.0f / 60.0f;
    Vec3 particle_step_gravity_{0.0f, -9.81f, 0.0f};
    const particles::ParticleSystemCpu* external_cpu_particles_ = nullptr;

    uint64_t frame_index_ = 0;
    uint32_t last_submitted_slot_ = 0;
    uint64_t last_alias_savings_bytes_ = 0;
    uint64_t last_aliased_bytes_ = 0;
    uint64_t last_unaliased_bytes_ = 0;
    bool vt_fallback_active_ = false;
    std::string vt_status_reason_;
    bool rt_fallback_active_ = false;
    std::string rt_status_reason_;
    FrameStats last_stats_{};
    float last_tracked_pass_ms_[27]{};

    // Rank 10 opt-in single-frame debug capture state (untouched on normal hot path)
    bool frame_debug_capture_armed_ = false;
    bool has_pending_frame_debug_capture_ = false;
    core::FrameDebugCaptureOptions frame_debug_opts_{};
    core::FrameDebugCapture pending_frame_debug_capture_{};
    bool pending_capture_had_overlays_ = false;
    rhi::CinematicPostParams cinematic_post_{};
    float last_cam_near_z_ = 0.1f;
    float last_cam_far_z_ = 500.0f;
    bool initialized_ = false;
};

} // namespace stratum::render
