#pragma once

#include "stratum/core/error.hpp"
#include "stratum/render/rt_core.hpp"
#include "stratum/rhi/vk_abi.hpp"
#include "stratum/rhi/vk_device.hpp"
#include "stratum/rhi/vk_rt.hpp"

#include <algorithm>
#include <array>
#include <cstdint>
#include <span>
#include <unordered_map>
#include <vector>

namespace stratum::render {

struct GpuInstanceData;
struct GpuMeshDesc;

struct RayTracingRendererInit {
    rhi::VkContext* ctx = nullptr;
    VkDescriptorSetLayout bindless_set_layout = VK_NULL_HANDLE;
    VkDescriptorSet bindless_tex_set = VK_NULL_HANDLE;
    VkSampler linear_sampler = VK_NULL_HANDLE;
    VkSampler depth_sampler = VK_NULL_HANDLE;
    VkSampler ibl_sampler = VK_NULL_HANDLE;
    std::array<VkBuffer, 2> scene_ubo_buffers{VK_NULL_HANDLE, VK_NULL_HANDLE};
    VkDeviceSize scene_ubo_size = 0u;
    std::array<VkBuffer, 2> lighting_ubo_buffers{VK_NULL_HANDLE, VK_NULL_HANDLE};
    VkDeviceSize lighting_ubo_size = 0u;
    std::array<VkBuffer, 2> light_buffers{VK_NULL_HANDLE, VK_NULL_HANDLE};
    VkImageView default_black_view = VK_NULL_HANDLE;
    VkImageView default_white_view = VK_NULL_HANDLE;
    VkImageView default_black_cube_view = VK_NULL_HANDLE;
    uint32_t width = 1280u;
    uint32_t height = 720u;
    RtQualityConfig quality{};
};

// Rank 29 Hardware Ray Tracing Renderer (VK_KHR_acceleration_structure + VK_KHR_ray_query +
// VK_KHR_ray_tracing_pipeline + aligned SBT).
// Manages static compacted BLASes, dynamic UPDATE_KHR refit BLASes (skinned/deformed meshes),
// double-buffered per-frame TLASes, multi-sample soft shadows + À-Trous denoiser,
// SBT off-screen GGX glossy reflections, and hardware RT-DDGI probe ray tracing.
class RayTracingRenderer {
public:
    static constexpr uint32_t kMaxFramesInFlight = 2u;

    RayTracingRenderer() = default;
    ~RayTracingRenderer() { shutdown(); }

    RayTracingRenderer(const RayTracingRenderer&) = delete;
    RayTracingRenderer& operator=(const RayTracingRenderer&) = delete;

    [[nodiscard]] Status init(const RayTracingRendererInit& info);
    void shutdown() noexcept;

    void set_quality(const RtQualityConfig& q) noexcept { quality_ = q; }
    [[nodiscard]] const RtQualityConfig& quality() const noexcept { return quality_; }
    void resize(uint32_t width, uint32_t height) noexcept {
        width_ = std::max(width, 1u);
        height_ = std::max(height, 1u);
    }

    // Marks a static mesh ID as dynamic/deformable so its BLAS uses ALLOW_UPDATE_BIT_KHR
    // and performs fast in-frame UPDATE_KHR refits whenever vertex data changes.
    void mark_mesh_dynamic(uint32_t gpu_mesh_id);

    // Invalidates a mesh's cached BLAS (e.g., on live mesh reimport).
    void invalidate_mesh(uint32_t gpu_mesh_id) noexcept;

    // Destroys cached static BLASes at indices >= new_count (tail-pop eviction) or all BLASes.
    void truncate_static_blases(size_t new_count) noexcept;
    void reset_static_blases() noexcept;

    // Ensures static compacted BLASes exist for all uploaded static meshes.
    [[nodiscard]] Status sync_static_blases(const rhi::GpuBuffer& vertex_buf,
                                            const rhi::GpuBuffer& index_buf,
                                            std::span<const GpuMeshDesc> mesh_descs);

    // Updates per-slot scene buffer & IBL/DDGI descriptors whenever Renderer reallocates buffers/views.
    void update_scene_descriptors(uint32_t slot,
                                  VkBuffer vertex_buf,
                                  VkBuffer index_buf,
                                  VkBuffer material_buf,
                                  VkImageView ibl_prefilter_view,
                                  VkImageView ibl_irradiance_view,
                                  VkBuffer ddgi_ubo_buf,
                                  VkImageView ddgi_probe_data_view,
                                  VkImageView ddgi_irradiance_view,
                                  VkBuffer ddgi_ray_buf);

    // Updates per-slot transient RenderGraph image views for shadow, reflection, denoise, and composite passes.
    void update_pass_views(uint32_t slot,
                           VkImageView prepass_depth_view,
                           VkImageView main_depth_view,
                           VkImageView normal_roughness_view,
                           VkImageView hdr_input_view,
                           VkImageView hdr_lit_output_view,
                           VkImageView shadow_raw_view,
                           VkImageView shadow_ping_view,
                           VkImageView shadow_denoised_view,
                           VkImageView refl_raw_view,
                           VkImageView refl_ping_view);

    // Builds per-frame TLAS instance array, dynamic BLAS refit queue, GpuRtInstanceDesc SSBO,
    // and GpuRtUniforms UBO for `frame_slot`.
    [[nodiscard]] Status prepare_frame(uint32_t frame_slot,
                                       uint32_t frame_index,
                                       const rhi::GpuBuffer& vertex_buf,
                                       const rhi::GpuBuffer& index_buf,
                                       std::span<const GpuInstanceData> instances,
                                       std::span<const GpuMeshDesc> static_mesh_descs,
                                       std::span<const GpuMeshDesc> skinned_mesh_descs,
                                       uint32_t skinned_desc_base,
                                       uint32_t tlas_instance_limit,
                                       bool rt_shadows_on,
                                       bool rt_reflections_on,
                                       bool rt_gi_on,
                                       uint32_t primary_local_light_idx,
                                       float sky_intensity);

    // Records dynamic BLAS build/UPDATE_KHR refits + per-frame TLAS build + barriers.
    void record_accel_builds(VkCommandBuffer cmd, uint32_t frame_slot);

    // Records multi-sample soft penumbra RT shadow ray queries (rt_shadows.comp).
    void record_rt_shadows(VkCommandBuffer cmd, uint32_t frame_slot);

    // Records a single edge-aware À-Trous shadow denoise step (pass_variant: 0=raw->ping, 1=ping->denoised, 2=raw->denoised, 3=denoised->ping).
    void record_shadow_denoise_step(VkCommandBuffer cmd, uint32_t frame_slot, uint32_t variant, int32_t step_size);

    // Records VK_KHR_ray_tracing_pipeline SBT reflections via vkCmdTraceRaysKHR.
    void record_rt_reflections(VkCommandBuffer cmd, uint32_t frame_slot);

    // Records a single edge-aware À-Trous reflection denoise step (variant: 0=raw->ping, 1=ping->raw).
    void record_refl_denoise_step(VkCommandBuffer cmd, uint32_t frame_slot, uint32_t variant, int32_t step_size);

    // Records final RT reflection composite onto hdr_input -> hdr_lit_output.
    void record_refl_composite(VkCommandBuffer cmd, uint32_t frame_slot);

    // Records hardware ray_query DDGI probe tracing into DdgiRenderer::ray_buffer() (rt_gi_trace.comp).
    void record_rt_gi_trace(VkCommandBuffer cmd, uint32_t frame_slot, uint32_t total_probes);

    [[nodiscard]] bool is_initialized() const noexcept { return initialized_; }
    [[nodiscard]] bool has_ray_query() const noexcept { return has_ray_query_; }
    [[nodiscard]] bool has_ray_tracing_pipeline() const noexcept { return has_rt_pipeline_; }
    [[nodiscard]] const RtGpuStats& gpu_stats() const noexcept { return gpu_stats_; }
    void mark_inactive() noexcept {
        gpu_stats_.active = false;
        gpu_stats_.rt_shadows_active = false;
        gpu_stats_.rt_reflections_active = false;
        gpu_stats_.rt_gi_active = false;
        gpu_stats_.tlas_instances = 0u;
        gpu_stats_.blas_refits_last_frame = 0u;
    }
    [[nodiscard]] VkBuffer rt_inst_desc_buffer(uint32_t slot) const noexcept {
        return slots_[slot % kMaxFramesInFlight].rt_inst_desc_buf.buffer;
    }
    [[nodiscard]] VkDeviceSize rt_inst_desc_buffer_size(uint32_t slot) const noexcept {
        return slots_[slot % kMaxFramesInFlight].rt_inst_desc_buf.size;
    }

private:
    struct StaticBlasEntry {
        rhi::GpuAccelerationStructure blas{};
        uint64_t uncompacted_bytes = 0ULL;
        uint32_t index_offset = 0u;
        uint32_t index_count = 0u;
        int32_t vertex_offset = 0;
        bool is_dynamic = false;
        bool needs_refit = false;
        bool built_once = false;
    };

    struct DynamicBlasEntry {
        rhi::GpuAccelerationStructure blas{};
        uint32_t index_offset = 0u;
        uint32_t index_count = 0u;
        int32_t vertex_offset = 0;
        VkDeviceAddress vertex_buf_addr = 0ULL;
        VkDeviceAddress index_buf_addr = 0ULL;
        bool built_once = false;
    };

    struct PendingBlasBuild {
        rhi::RtBlasBuildDesc desc{};
        rhi::GpuAccelerationStructure* target = nullptr;
        bool* built_once_flag = nullptr;
        bool is_update = false;
    };

    struct FrameSlot {
        rhi::GpuAccelerationStructure tlas{};
        rhi::GpuBuffer tlas_inst_buf{};
        rhi::GpuBuffer tlas_scratch_buf{};
        rhi::GpuBuffer blas_scratch_buf{};
        rhi::GpuBuffer rt_inst_desc_buf{};
        rhi::GpuBuffer rt_ubo_buf{};
        uint32_t inst_capacity = 0u;
        uint32_t submitted_tlas_instances = 0u;

        // Per-slot dynamic BLAS cache for skinned/per-frame-slice meshes
        std::unordered_map<uint32_t, DynamicBlasEntry> skinned_blases;
        std::vector<PendingBlasBuild> pending_blas_builds;

        VkDescriptorSet shadows_set = VK_NULL_HANDLE;
        VkDescriptorSet refl_set = VK_NULL_HANDLE;
        VkDescriptorSet gi_set = VK_NULL_HANDLE;
        // Shadow denoise variants: 0=raw->ping, 1=ping->denoised, 2=raw->denoised, 3=denoised->ping
        std::array<VkDescriptorSet, 4> denoise_shadow_sets{};
        // Reflection denoise variants: 0=raw->ping, 1=ping->raw
        std::array<VkDescriptorSet, 2> denoise_refl_sets{};
        VkDescriptorSet composite_refl_set = VK_NULL_HANDLE;

        VkBuffer bound_vertex_buf = VK_NULL_HANDLE;
        VkBuffer bound_index_buf = VK_NULL_HANDLE;
        VkBuffer bound_material_buf = VK_NULL_HANDLE;
        VkImageView bound_ibl_prefilter_view = VK_NULL_HANDLE;
        VkImageView bound_ibl_irradiance_view = VK_NULL_HANDLE;
        VkBuffer bound_ddgi_ubo_buf = VK_NULL_HANDLE;
        VkImageView bound_ddgi_probe_data_view = VK_NULL_HANDLE;
        VkImageView bound_ddgi_irradiance_view = VK_NULL_HANDLE;
        VkBuffer bound_ddgi_ray_buf = VK_NULL_HANDLE;
    };

    [[nodiscard]] Status ensure_slot_tlas_capacity(uint32_t slot, uint32_t need_instances);
    [[nodiscard]] Status ensure_slot_blas_scratch(uint32_t slot, VkDeviceSize need_bytes);
    void write_slot_tlas_and_static_descriptors(uint32_t slot);
    void destroy_all_blases() noexcept;

    rhi::VkContext* ctx_ = nullptr;
    VkDescriptorSetLayout bindless_set_layout_ = VK_NULL_HANDLE;
    VkDescriptorSet bindless_tex_set_ = VK_NULL_HANDLE;
    VkSampler linear_sampler_ = VK_NULL_HANDLE;
    VkSampler depth_sampler_ = VK_NULL_HANDLE;
    VkSampler ibl_sampler_ = VK_NULL_HANDLE;
    VkImageView default_black_view_ = VK_NULL_HANDLE;
    VkImageView default_white_view_ = VK_NULL_HANDLE;
    VkImageView default_black_cube_view_ = VK_NULL_HANDLE;

    std::array<VkBuffer, kMaxFramesInFlight> scene_ubo_buffers_{VK_NULL_HANDLE, VK_NULL_HANDLE};
    VkDeviceSize scene_ubo_size_ = 0u;
    std::array<VkBuffer, kMaxFramesInFlight> lighting_ubo_buffers_{VK_NULL_HANDLE, VK_NULL_HANDLE};
    VkDeviceSize lighting_ubo_size_ = 0u;
    std::array<VkBuffer, kMaxFramesInFlight> light_buffers_{VK_NULL_HANDLE, VK_NULL_HANDLE};

    // 1x1 permanently-GENERAL dummy storage images for strict format typing in rt_denoise.comp
    rhi::GpuImage dummy_shadow_storage_{};
    rhi::GpuImage dummy_color_storage_{};
    rhi::GpuBuffer dummy_ddgi_ubo_{};
    rhi::GpuBuffer dummy_ddgi_ray_buf_{};

    VkDescriptorPool desc_pool_ = VK_NULL_HANDLE;
    VkDescriptorSetLayout shadows_set_layout_ = VK_NULL_HANDLE;
    VkDescriptorSetLayout denoise_set_layout_ = VK_NULL_HANDLE;
    VkDescriptorSetLayout refl_set_layout_ = VK_NULL_HANDLE;
    VkDescriptorSetLayout gi_set_layout_ = VK_NULL_HANDLE;

    VkPipelineLayout shadows_pipe_layout_ = VK_NULL_HANDLE;
    VkPipelineLayout denoise_pipe_layout_ = VK_NULL_HANDLE;
    VkPipelineLayout refl_pipe_layout_ = VK_NULL_HANDLE;
    VkPipelineLayout gi_pipe_layout_ = VK_NULL_HANDLE;

    VkPipeline shadows_pipeline_ = VK_NULL_HANDLE;
    VkPipeline denoise_pipeline_ = VK_NULL_HANDLE;
    VkPipeline refl_pipeline_ = VK_NULL_HANDLE;
    VkPipeline gi_pipeline_ = VK_NULL_HANDLE;
    rhi::GpuSbt refl_sbt_{};

    std::vector<StaticBlasEntry> static_blases_;
    VkDeviceAddress cached_vertex_buf_addr_ = 0ULL;
    VkDeviceAddress cached_index_buf_addr_ = 0ULL;
    std::array<FrameSlot, kMaxFramesInFlight> slots_{};
    std::vector<VkAccelerationStructureInstanceKHR> cpu_tlas_instances_;
    std::vector<GpuRtInstanceDesc> cpu_rt_inst_descs_;

    uint32_t width_ = 1280u;
    uint32_t height_ = 720u;
    RtQualityConfig quality_{};
    RtGpuStats gpu_stats_{};
    bool has_ray_query_ = false;
    bool has_rt_pipeline_ = false;
    bool initialized_ = false;
};

} // namespace stratum::render
