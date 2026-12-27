#pragma once

#include "stratum/core/error.hpp"
#include "stratum/core/math.hpp"
#include "stratum/render/gi_core.hpp"
#include "stratum/rhi/vk_abi.hpp"
#include "stratum/rhi/vk_device.hpp"

#include <array>
#include <cstdint>
#include <span>
#include <vector>

namespace stratum::render {

struct GpuInstanceData;
struct GpuMeshDesc;

struct DdgiRendererInit {
    rhi::VkContext* ctx = nullptr;
    VkDescriptorSetLayout bindless_set_layout = VK_NULL_HANDLE;
    VkDescriptorSet bindless_tex_set = VK_NULL_HANDLE;
    VkSampler linear_sampler = VK_NULL_HANDLE;
    VkSampler shadow_sampler = VK_NULL_HANDLE;
    VkSampler ibl_sampler = VK_NULL_HANDLE;
    std::array<VkBuffer, 2> scene_ubo_buffers{VK_NULL_HANDLE, VK_NULL_HANDLE};
    VkDeviceSize scene_ubo_size = 0u;
    std::array<VkBuffer, 2> lighting_ubo_buffers{VK_NULL_HANDLE, VK_NULL_HANDLE};
    VkDeviceSize lighting_ubo_size = 0u;
    std::array<VkBuffer, 2> light_buffers{VK_NULL_HANDLE, VK_NULL_HANDLE};
    VkImageView default_black_view = VK_NULL_HANDLE;
    DdgiVolumeConfig volume_config{};
};

// Rank 26 Geometry-Aware Dynamic Diffuse GI (Voxel-Card DDGI) GPU compute pipeline.
// Owns the 64x32x64 6-direction surface radiance voxel cache, 64-ray Fibonacci DDA
// probe tracer, octahedral irradiance (8x8 + 1px border) and Chebyshev visibility
// (16x16 + 1px border) atlases, and probe relocation data image.
class DdgiRenderer {
public:
    static constexpr uint32_t kMaxFramesInFlight = 2u;

    DdgiRenderer() = default;
    ~DdgiRenderer() { shutdown(); }

    DdgiRenderer(const DdgiRenderer&) = delete;
    DdgiRenderer& operator=(const DdgiRenderer&) = delete;

    [[nodiscard]] Status init(const DdgiRendererInit& info);
    void shutdown() noexcept;

    // Updates DDGI volume parameters. Sets `out_atlases_recreated = true` when probe
    // counts changed and atlas VkImages/VkImageViews were recreated.
    [[nodiscard]] Status set_config(const DdgiVolumeConfig& cfg, bool& out_atlases_recreated);
    void reset_history() noexcept;

    // Updates per-slot scene buffer & shadow/IBL image descriptors whenever Renderer
    // allocates or resizes mesh/material buffers or shadow/IBL render targets.
    void update_scene_descriptors(uint32_t slot,
                                  VkBuffer vertex_buf,
                                  VkBuffer index_buf,
                                  VkBuffer material_buf,
                                  VkImageView shadow_view,
                                  VkImageView csm_view,
                                  VkImageView local_atlas_view,
                                  VkImageView ibl_irradiance_view);

    // Collects visible opaque instances overlapping the DDGI volume and uploads the
    // per-frame GpuDdgiUniforms and GpuDdgiVoxelInstance list.
    [[nodiscard]] Status prepare_frame(uint32_t frame_slot,
                                       uint32_t frame_index,
                                       std::span<const GpuInstanceData> instances,
                                       std::span<const GpuMeshDesc> static_mesh_descs,
                                       std::span<const GpuMeshDesc> skinned_mesh_descs,
                                       uint32_t skinned_desc_base,
                                       uint32_t opaque_count,
                                       uint32_t custom_opaque_count);

    // Records voxel clear -> gi_voxelize (rasterize + resolve) -> gi_trace_probes ->
    // gi_probe_update (irradiance + visibility + border copy + relocation).
    // Assumes irradiance_atlas, visibility_atlas, and probe_data_img are in GENERAL layout.
    void record_update(VkCommandBuffer cmd, uint32_t frame_slot);

    // Rank 29 Hardware RT-DDGI upgrade: runs ONLY gi_probe_update (irradiance + visibility +
    // border copy + relocation) after RayTracingRenderer::record_rt_gi_trace has populated ray_buf_.
    void record_probe_update_only(VkCommandBuffer cmd, uint32_t frame_slot);

    // Lightweight per-frame UBO update when hardware RT-DDGI skips voxelization.
    void prepare_frame_rt_only(uint32_t frame_slot, uint32_t frame_index, uint32_t tlas_instances) noexcept;

    [[nodiscard]] bool is_initialized() const noexcept { return initialized_; }
    [[nodiscard]] const DdgiVolumeConfig& config() const noexcept { return config_; }
    [[nodiscard]] const DdgiGpuStats& gpu_stats() const noexcept { return gpu_stats_; }
    [[nodiscard]] uint32_t total_probe_count() const noexcept {
        return probe_count_x_ * probe_count_y_ * probe_count_z_;
    }

    [[nodiscard]] VkBuffer ddgi_ubo_buffer(uint32_t slot) const noexcept {
        return slots_[slot % kMaxFramesInFlight].ddgi_ubo_buf.buffer;
    }
    [[nodiscard]] const rhi::GpuImage& irradiance_atlas() const noexcept { return irradiance_atlas_; }
    [[nodiscard]] const rhi::GpuImage& visibility_atlas() const noexcept { return visibility_atlas_; }
    [[nodiscard]] const rhi::GpuImage& probe_data_image() const noexcept { return probe_data_img_; }
    [[nodiscard]] VkBuffer ray_buffer() const noexcept { return ray_buf_.buffer; }
    [[nodiscard]] VkDeviceSize ray_buffer_size() const noexcept { return ray_buf_.size; }

private:
    struct SlotBuffers {
        rhi::GpuBuffer ddgi_ubo_buf{};
        rhi::GpuBuffer voxel_inst_buf{};
        uint32_t voxel_inst_capacity = 0u;
        uint32_t submitted_instances = 0u;
        uint32_t submitted_tris = 0u;

        VkDescriptorSet voxelize_set = VK_NULL_HANDLE;
        VkDescriptorSet trace_set = VK_NULL_HANDLE;
        VkDescriptorSet update_set = VK_NULL_HANDLE;

        VkBuffer bound_vertex_buf = VK_NULL_HANDLE;
        VkBuffer bound_index_buf = VK_NULL_HANDLE;
        VkBuffer bound_material_buf = VK_NULL_HANDLE;
        VkImageView bound_shadow_view = VK_NULL_HANDLE;
        VkImageView bound_csm_view = VK_NULL_HANDLE;
        VkImageView bound_local_atlas_view = VK_NULL_HANDLE;
        VkImageView bound_ibl_view = VK_NULL_HANDLE;
    };

    [[nodiscard]] Status create_voxel_resources();
    void destroy_voxel_resources() noexcept;

    [[nodiscard]] Status create_probe_resources();
    void destroy_probe_resources() noexcept;

    [[nodiscard]] Status ensure_slot_instance_capacity(uint32_t slot, uint32_t need_instances);
    void write_static_descriptors(uint32_t slot);

    rhi::VkContext* ctx_ = nullptr;
    VkDescriptorSetLayout bindless_set_layout_ = VK_NULL_HANDLE;
    VkDescriptorSet bindless_tex_set_ = VK_NULL_HANDLE;
    VkSampler linear_sampler_ = VK_NULL_HANDLE;
    VkSampler shadow_sampler_ = VK_NULL_HANDLE;
    VkSampler ibl_sampler_ = VK_NULL_HANDLE;
    VkImageView default_black_view_ = VK_NULL_HANDLE;

    std::array<VkBuffer, kMaxFramesInFlight> scene_ubo_buffers_{VK_NULL_HANDLE, VK_NULL_HANDLE};
    VkDeviceSize scene_ubo_size_ = 0u;
    std::array<VkBuffer, kMaxFramesInFlight> lighting_ubo_buffers_{VK_NULL_HANDLE, VK_NULL_HANDLE};
    VkDeviceSize lighting_ubo_size_ = 0u;
    std::array<VkBuffer, kMaxFramesInFlight> light_buffers_{VK_NULL_HANDLE, VK_NULL_HANDLE};

    VkDescriptorPool desc_pool_ = VK_NULL_HANDLE;
    VkDescriptorSetLayout voxelize_set_layout_ = VK_NULL_HANDLE;
    VkDescriptorSetLayout trace_set_layout_ = VK_NULL_HANDLE;
    VkDescriptorSetLayout update_set_layout_ = VK_NULL_HANDLE;

    VkPipelineLayout voxelize_pipe_layout_ = VK_NULL_HANDLE;
    VkPipelineLayout trace_pipe_layout_ = VK_NULL_HANDLE;
    VkPipelineLayout update_pipe_layout_ = VK_NULL_HANDLE;

    VkPipeline voxelize_pipeline_ = VK_NULL_HANDLE;
    VkPipeline trace_pipeline_ = VK_NULL_HANDLE;
    VkPipeline update_pipeline_ = VK_NULL_HANDLE;

    // 64x32x64 6-direction voxel-card volume + atomic accumulation SSBOs
    rhi::GpuImage voxel_cards_img_{};
    rhi::GpuImage voxel_occ_img_{};
    rhi::GpuBuffer voxel_accum_buf_{};
    rhi::GpuBuffer voxel_occ_buf_{};

    // DDGI octahedral probe atlases + relocation texture + ray payload buffer
    rhi::GpuImage irradiance_atlas_{};
    rhi::GpuImage visibility_atlas_{};
    rhi::GpuImage probe_data_img_{};
    rhi::GpuBuffer ray_buf_{};

    std::array<SlotBuffers, kMaxFramesInFlight> slots_{};
    std::vector<GpuDdgiVoxelInstance> cpu_voxel_instances_;

    DdgiVolumeConfig config_{};
    DdgiGpuStats gpu_stats_{};
    uint32_t probe_count_x_ = kDdgiDefaultProbesX;
    uint32_t probe_count_y_ = kDdgiDefaultProbesY;
    uint32_t probe_count_z_ = kDdgiDefaultProbesZ;
    bool history_reset_pending_ = true;
    bool initialized_ = false;
};

} // namespace stratum::render
