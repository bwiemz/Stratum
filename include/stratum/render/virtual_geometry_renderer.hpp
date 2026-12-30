#pragma once

#include "stratum/assets/mesh.hpp"
#include "stratum/assets/virtual_geometry.hpp"
#include "stratum/core/error.hpp"
#include "stratum/core/math.hpp"
#include "stratum/rhi/vk_abi.hpp"
#include "stratum/rhi/vk_device.hpp"

#include <array>
#include <cstdint>
#include <span>
#include <unordered_map>
#include <vector>

namespace stratum::render {

struct alignas(16) GpuVGeoUniforms {
    uint32_t vgeo_instance_count = 0u;
    uint32_t total_candidate_clusters = 0u;
    uint32_t hiz_width = 1u;
    uint32_t hiz_height = 1u;
    uint32_t hiz_mip_count = 1u;
    uint32_t prev_hiz_valid = 0u;
    uint32_t max_visible_clusters = 0u;
    uint32_t flags = 0u; // bit 0: enable_hiz_occlusion, bit 1: enable_cone_cull
    float error_threshold_px = 1.5f;
    float proj_scale_px = 720.0f;
    float near_z = 0.05f;
    float pad0 = 0.0f;
};
static_assert(sizeof(GpuVGeoUniforms) == 48);

struct alignas(16) GpuVGeoInstance {
    uint32_t scene_inst_idx = 0u;
    uint32_t cluster_offset = 0u;
    uint32_t cluster_count = 0u;
    uint32_t candidate_prefix_end = 0u;
};
static_assert(sizeof(GpuVGeoInstance) == 16);

struct alignas(16) GpuVGeoCounters {
    uint32_t phase1_task_x = 0u;
    uint32_t phase1_task_y = 0u;
    uint32_t phase1_task_z = 0u;
    uint32_t phase1_visible = 0u;
    uint32_t phase2_task_x = 0u;
    uint32_t phase2_task_y = 0u;
    uint32_t phase2_task_z = 0u;
    uint32_t phase2_visible = 0u;
    uint32_t phase2_cull_x = 0u;
    uint32_t phase2_cull_y = 0u;
    uint32_t phase2_cull_z = 0u;
    uint32_t phase1_occluded = 0u;
    uint32_t cut_selected = 0u;
    uint32_t frustum_culled = 0u;
    uint32_t cone_culled = 0u;
    uint32_t hiz_occluded_final = 0u;
    uint32_t phase1_drawn_tris = 0u;
    uint32_t phase2_drawn_tris = 0u;
    uint32_t pad0 = 0u;
    uint32_t pad1 = 0u;
};
static_assert(sizeof(GpuVGeoCounters) == 80);

struct VGeoGpuStats {
    uint32_t registered_meshes = 0u;
    uint32_t total_dag_clusters = 0u;
    uint32_t submitted_instances = 0u;
    uint32_t candidate_clusters = 0u;
    uint32_t cut_selected_clusters = 0u;
    uint32_t frustum_culled_clusters = 0u;
    uint32_t cone_culled_clusters = 0u;
    uint32_t hiz_occluded_clusters = 0u;
    uint32_t phase1_visible_clusters = 0u;
    uint32_t phase2_visible_clusters = 0u;
    uint32_t drawn_clusters = 0u;
    uint32_t drawn_triangles = 0u;
    uint32_t hiz_mip_count = 0u;
    bool mesh_shader_supported = false;
    bool using_mesh_shaders = false;
    bool active = false;
};

struct VGeoSubmittedInstance {
    uint32_t scene_inst_idx = 0u;
    uint64_t mesh_asset_id = 0u;
};

struct VirtualGeometryRendererInit {
    rhi::VkContext* ctx = nullptr;
    VkDescriptorSetLayout pbr_nextgen_set_layout = VK_NULL_HANDLE;
    VkDescriptorSetLayout bindless_set_layout = VK_NULL_HANDLE;
    VkSampler depth_sampler = VK_NULL_HANDLE;
    std::array<VkBuffer, 2> scene_ubo_buffers{VK_NULL_HANDLE, VK_NULL_HANDLE};
    VkDeviceSize scene_ubo_size = 0u;
    uint32_t width = 1280u;
    uint32_t height = 720u;
    VkImageView depth_view = VK_NULL_HANDLE;
    bool prefer_mesh_shaders = true;
    float error_threshold_px = 1.5f;
    uint32_t min_mesh_triangles = 256u;
};

// Rank 27 Virtualized Geometry Renderer:
// - Unified GPU Hierarchical Cluster DAG pool (vertices, DagCluster nodes, local cluster indices, flat fallback indices)
// - Conservative MAX-depth R32F Hi-Z pyramid (`hiz_build.comp`)
// - Two-phase GPU occlusion + screen-space projected-error DAG cut culling (`vgeo_cull.comp`)
// - Dual draw path: native `VK_EXT_mesh_shader` (`vgeo.task` + `vgeo.mesh`) OR universal
//   compute-cull + `vkCmdDrawIndexedIndirectCount` (`vgeo_indirect.vert`), both shading via `pbr_nextgen.frag`.
class VirtualGeometryRenderer {
public:
    static constexpr uint32_t kMaxFramesInFlight = 2u;
    static constexpr uint32_t kMaxHizMips = 16u;

    VirtualGeometryRenderer() = default;
    ~VirtualGeometryRenderer() { shutdown(); }

    VirtualGeometryRenderer(const VirtualGeometryRenderer&) = delete;
    VirtualGeometryRenderer& operator=(const VirtualGeometryRenderer&) = delete;

    [[nodiscard]] Status init(const VirtualGeometryRendererInit& info);
    void shutdown() noexcept;

    [[nodiscard]] Status resize(uint32_t width, uint32_t height, VkImageView depth_view);
    void set_options(bool prefer_mesh_shaders, float error_threshold_px, uint32_t min_mesh_triangles) noexcept;
    void reset_history() noexcept { prev_hiz_valid_ = false; }

    // Lazily builds and uploads a Hierarchical Cluster DAG for meshes meeting the triangle threshold
    // (or when `force_register == true`).
    [[nodiscard]] Status sync_mesh_dag(uint64_t mesh_asset_id,
                                       const assets::MeshData& mesh,
                                       bool force_register = false);
    [[nodiscard]] Status register_prebuilt_dag(uint64_t mesh_asset_id, const assets::ClusterDag& dag);
    bool invalidate_mesh(uint64_t mesh_asset_id) noexcept;
    [[nodiscard]] bool has_mesh(uint64_t mesh_asset_id) const noexcept {
        return mesh_entries_.contains(mesh_asset_id);
    }

    // Refreshes per-slot Scene instance / prev-instance buffer bindings whenever Renderer resizes them.
    void update_scene_buffers(uint32_t slot, VkBuffer instance_buf, VkBuffer prev_instance_buf);

    // Uploads per-frame VGeo instances and uniform parameters for `frame_slot`.
    [[nodiscard]] Status prepare_frame(uint32_t frame_slot,
                                       std::span<const VGeoSubmittedInstance> submitted_instances,
                                       float proj_scale_px,
                                       float near_z);

    // Records Phase 1 GPU DAG cut + frustum + cone + prev-HiZ occlusion cull.
    void record_cull_phase1(VkCommandBuffer cmd, uint32_t frame_slot);

    // Records Phase 2 disoccluded candidate retry against current-frame Hi-Z + stats copy to readback.
    void record_cull_phase2(VkCommandBuffer cmd, uint32_t frame_slot);

    // Records Phase 1 (phase=0) or Phase 2 (phase=1) graphics draw via VK_EXT_mesh_shader or indirect fallback.
    void record_draw_phase(VkCommandBuffer cmd,
                           uint32_t frame_slot,
                           uint32_t phase,
                           VkDescriptorSet pbr_nextgen_set,
                           VkDescriptorSet bindless_tex_set,
                           VkImageView hdr_view,
                           VkImageView velocity_view,
                           VkImageView normal_roughness_view,
                           VkImageView reactive_view,
                           VkImageView depth_view,
                           uint32_t width,
                           uint32_t height);

    // Records full conservative MAX-depth Hi-Z pyramid build from `depth_img_` (all mips stay in GENERAL).
    void record_hiz_build(VkCommandBuffer cmd, bool mark_history_valid);

    // Non-stalling readback of the previous frame's counters from `frame_slot`'s readback buffer.
    void readback_slot_stats(uint32_t frame_slot) noexcept;

    [[nodiscard]] bool is_initialized() const noexcept { return initialized_; }
    [[nodiscard]] bool has_submitted_work(uint32_t frame_slot) const noexcept {
        return initialized_ && slots_[frame_slot % kMaxFramesInFlight].submitted_candidates > 0u;
    }
    [[nodiscard]] bool mesh_shader_active() const noexcept {
        return initialized_ && ctx_ && ctx_->has_mesh_shader() && prefer_mesh_shaders_ &&
               mesh_pipeline_ != VK_NULL_HANDLE;
    }
    [[nodiscard]] const rhi::GpuImage& hiz_image() const noexcept { return hiz_img_; }
    [[nodiscard]] uint32_t hiz_mip_count() const noexcept { return hiz_mip_count_; }
    [[nodiscard]] VkBuffer counters_buffer(uint32_t slot) const noexcept {
        return slots_[slot % kMaxFramesInFlight].counters_buf.buffer;
    }
    [[nodiscard]] const VGeoGpuStats& gpu_stats() const noexcept { return gpu_stats_; }

private:
    struct MeshDagEntry {
        uint32_t cluster_offset = 0u;
        uint32_t cluster_count = 0u;
        uint32_t lod_count = 0u;
        uint32_t leaf_cluster_count = 0u;
        uint32_t root_cluster_count = 0u;
    };

    struct SlotResources {
        rhi::GpuBuffer vgeo_ubo_buf{};
        rhi::GpuBuffer vgeo_inst_buf{};
        rhi::GpuBuffer counters_buf{};
        rhi::GpuBuffer readback_buf{};
        rhi::GpuBuffer phase1_vis_buf{};
        rhi::GpuBuffer phase1_ind_buf{};
        rhi::GpuBuffer occluded_cand_buf{};
        rhi::GpuBuffer phase2_vis_buf{};
        rhi::GpuBuffer phase2_ind_buf{};

        uint32_t inst_capacity = 0u;
        uint32_t visible_capacity = 0u;
        uint32_t submitted_instances = 0u;
        uint32_t submitted_candidates = 0u;
        bool has_submitted_readback = false;

        VkDescriptorSet cull_set = VK_NULL_HANDLE;
        VkDescriptorSet draw_set_phase1 = VK_NULL_HANDLE;
        VkDescriptorSet draw_set_phase2 = VK_NULL_HANDLE;

        VkBuffer bound_instance_buf = VK_NULL_HANDLE;
        VkBuffer bound_prev_instance_buf = VK_NULL_HANDLE;
    };

    [[nodiscard]] Status create_pipelines();
    void destroy_pipelines() noexcept;

    [[nodiscard]] Status create_hiz_resources(uint32_t width, uint32_t height, VkImageView depth_view);
    void destroy_hiz_resources() noexcept;

    [[nodiscard]] Status ensure_dag_gpu_capacity(size_t need_verts,
                                                 size_t need_clusters,
                                                 size_t need_cverts,
                                                 size_t need_ctris,
                                                 size_t need_flat_indices);
    [[nodiscard]] Status upload_pending_dag_data();

    [[nodiscard]] Status ensure_slot_capacity(uint32_t slot, uint32_t need_insts, uint32_t need_visible);
    void write_slot_descriptors(uint32_t slot);
    [[nodiscard]] VkShaderModule create_shader_module(const uint32_t* code, size_t size_bytes);

    rhi::VkContext* ctx_ = nullptr;
    VkDescriptorSetLayout pbr_nextgen_set_layout_ = VK_NULL_HANDLE;
    VkDescriptorSetLayout bindless_set_layout_ = VK_NULL_HANDLE;
    VkSampler depth_sampler_ = VK_NULL_HANDLE;
    std::array<VkBuffer, kMaxFramesInFlight> scene_ubo_buffers_{VK_NULL_HANDLE, VK_NULL_HANDLE};
    VkDeviceSize scene_ubo_size_ = 0u;

    VkDescriptorPool desc_pool_ = VK_NULL_HANDLE;
    VkSampler hiz_sampler_ = VK_NULL_HANDLE;
    VkDescriptorSetLayout hiz_set_layout_ = VK_NULL_HANDLE;
    VkDescriptorSetLayout cull_set_layout_ = VK_NULL_HANDLE;
    VkDescriptorSetLayout draw_set_layout_ = VK_NULL_HANDLE;

    VkPipelineLayout hiz_pipe_layout_ = VK_NULL_HANDLE;
    VkPipelineLayout cull_pipe_layout_ = VK_NULL_HANDLE;
    VkPipelineLayout mesh_pipe_layout_ = VK_NULL_HANDLE;
    VkPipelineLayout indirect_pipe_layout_ = VK_NULL_HANDLE;

    VkPipeline hiz_pipeline_ = VK_NULL_HANDLE;
    VkPipeline cull_pipeline_ = VK_NULL_HANDLE;
    VkPipeline mesh_pipeline_ = VK_NULL_HANDLE;
    VkPipeline indirect_pipeline_ = VK_NULL_HANDLE;

    // Conservative MAX-depth Hi-Z pyramid
    rhi::GpuImage hiz_img_{};
    std::array<VkImageView, kMaxHizMips> hiz_mip_views_{};
    std::array<VkDescriptorSet, kMaxHizMips> hiz_mip_sets_{};
    uint32_t hiz_width_ = 0u;
    uint32_t hiz_height_ = 0u;
    uint32_t hiz_mip_count_ = 0u;
    VkImageView bound_depth_view_ = VK_NULL_HANDLE;
    bool prev_hiz_valid_ = false;

    // Unified global Cluster DAG GPU pool
    std::unordered_map<uint64_t, MeshDagEntry> mesh_entries_;
    std::vector<assets::PackedVertex> cpu_vertices_;
    std::vector<assets::DagCluster> cpu_clusters_;
    std::vector<uint32_t> cpu_cluster_verts_;
    std::vector<uint32_t> cpu_cluster_tris_;
    std::vector<uint32_t> cpu_flat_indices_;

    rhi::GpuBuffer vgeo_vertex_buf_{};
    rhi::GpuBuffer dag_cluster_buf_{};
    rhi::GpuBuffer cluster_vertex_buf_{};
    rhi::GpuBuffer cluster_tri_buf_{};
    rhi::GpuBuffer flat_index_buf_{};

    size_t gpu_vertex_cap_ = 0u;
    size_t gpu_cluster_cap_ = 0u;
    size_t gpu_cvert_cap_ = 0u;
    size_t gpu_ctri_cap_ = 0u;
    size_t gpu_flat_idx_cap_ = 0u;
    size_t uploaded_vertices_ = 0u;
    size_t uploaded_clusters_ = 0u;
    size_t uploaded_cverts_ = 0u;
    size_t uploaded_ctris_ = 0u;
    size_t uploaded_flat_indices_ = 0u;

    std::array<SlotResources, kMaxFramesInFlight> slots_{};
    std::vector<GpuVGeoInstance> cpu_vgeo_instances_;

    bool prefer_mesh_shaders_ = true;
    float error_threshold_px_ = 1.5f;
    uint32_t min_mesh_triangles_ = 256u;
    VGeoGpuStats gpu_stats_{};
    bool initialized_ = false;
};

} // namespace stratum::render
