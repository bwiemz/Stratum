#pragma once

#include "stratum/assets/mesh.hpp"
#include "stratum/core/error.hpp"
#include "stratum/core/math.hpp"
#include "stratum/ecs/entity.hpp"
#include "stratum/ecs/world.hpp"
#include "stratum/physics/cloth_sim.hpp"
#include "stratum/physics/hair_sim.hpp"
#include "stratum/rhi/vk_abi.hpp"
#include "stratum/rhi/vk_device.hpp"

#include <array>
#include <cstdint>
#include <functional>
#include <span>
#include <unordered_map>
#include <vector>

namespace stratum::render {

struct SkinnedTargetSlice;

struct ClothHairGpuStats {
    uint32_t active_cloth_entities = 0u;
    uint32_t active_cloth_vertices = 0u;
    uint32_t active_cloth_triangles = 0u;
    uint32_t gpu_cloth_entities = 0u;
    uint32_t active_hair_entities = 0u;
    uint32_t active_hair_guide_strands = 0u;
    uint32_t active_hair_child_strands = 0u;
    uint32_t active_hair_ribbon_vertices = 0u;
    uint32_t gpu_hair_entities = 0u;
    uint32_t cached_cloth_entities = 0u;
    uint32_t cached_hair_entities = 0u;
};

struct ClothHairRendererInit {
    rhi::VkContext* ctx = nullptr;
    VkDescriptorSetLayout pbr_nextgen_set_layout = VK_NULL_HANDLE;
    VkFormat hdr_format = VK_FORMAT_R16G16B16A16_SFLOAT;
    VkFormat velocity_format = VK_FORMAT_R16G16_SFLOAT;
    VkFormat normal_roughness_format = VK_FORMAT_R8G8B8A8_UNORM;
    VkFormat depth_format = VK_FORMAT_D32_SFLOAT;
};

struct ClothHairStepParams {
    uint32_t fixed_steps = 1u;
    float fixed_dt = 1.0f / 60.0f;
    Vec3 world_gravity{0.0f, -9.81f, 0.0f};
    const physics::PhysicsWorld* physics_world = nullptr;
    physics::BoneMatrixLookupFn bone_lookup{};
    physics::BoneIndexLookupFn bone_index_lookup{};
};

using DynamicMeshSliceAllocFn = std::function<Result<SkinnedTargetSlice>(
    uint64_t entity_packed,
    uint64_t base_mesh_asset_id,
    uint32_t vertex_count,
    const Float4* bounds_sphere_override)>;

// Rank 31 GPU Compute XPBD Cloth & Hair Simulator + Marschner / Kajiya-Kay Dual-Lobe Hair Ribbon Renderer.
// Supports both GPU compute XPBD (use_gpu_compute=true) and deterministic CPU XPBD upload fallback
// (use_gpu_compute=false), writing cloth vertices directly into Renderer's dynamic vertex_buf_ slice
// (feeding PBR, CSM shadows, DDGI, and Rank 29 dynamic BLAS UPDATE_KHR refits) and rendering tapered
// hair ribbons with exact motion velocity output (feeding Rank 30 Temporal Upscaling) & shadow casting.
class ClothHairRenderer {
public:
    static constexpr uint32_t kMaxFramesInFlight = 2u;
    static constexpr uint32_t kMaxCollidersPerEntity = 16u;

    ClothHairRenderer() = default;
    ~ClothHairRenderer() { shutdown(); }

    ClothHairRenderer(const ClothHairRenderer&) = delete;
    ClothHairRenderer& operator=(const ClothHairRenderer&) = delete;

    [[nodiscard]] Status init(const ClothHairRendererInit& info);
    void shutdown() noexcept;
    void reset_simulations() noexcept;

    // Prepares per-frame GPU cloth & hair compute dispatches (or CPU fallback staging uploads),
    // allocating dynamic vertex_buf_ slices for active cloth entities so Shadow, PBR, and Rank 29
    // dynamic BLAS refit consume the deformed vertices automatically in the same frame.
    [[nodiscard]] Status prepare_frame(const ecs::World& world,
                                       uint32_t frame_slot,
                                       VkBuffer renderer_vertex_buf,
                                       const ClothHairStepParams& step_params,
                                       const DynamicMeshSliceAllocFn& alloc_cloth_slice);

    // Records GPU compute XPBD cloth + hair dispatches (or CPU staging uploads) and exact
    // VkBufferMemoryBarrier2 synchronization before Shadow / RtAccelBuild / PBR passes.
    // Returns true if renderer_vertex_buf was written (via compute or copy).
    bool record_compute(VkCommandBuffer cmd,
                        uint32_t frame_slot,
                        VkBuffer renderer_vertex_buf,
                        VkQueryPool timestamp_pool,
                        uint32_t ts_begin,
                        uint32_t ts_end,
                        bool had_prior_skinning_writes,
                        bool* out_wrote_timestamps = nullptr);

    // Records camera-facing tapered Marschner / Kajiya-Kay hair ribbon draws inside the active PBR pass.
    void record_hair_draws(VkCommandBuffer cmd,
                           uint32_t frame_slot,
                           VkDescriptorSet pbr_nextgen_set,
                           bool nextgen_pbr,
                           uint32_t target_width,
                           uint32_t target_height);

    // Records hair ribbon depth/shadow draws inside Shadow, CSM, LocalShadowAtlas, or RtDepthPrepass.
    void record_hair_shadow_draws(VkCommandBuffer cmd,
                                  uint32_t frame_slot,
                                  const Mat4& light_vp,
                                  uint32_t target_width,
                                  uint32_t target_height,
                                  int32_t viewport_x = 0,
                                  int32_t viewport_y = 0);

    // Synchronous readback helpers for GPU-vs-CPU parity verification tests (calls vkDeviceWaitIdle).
    [[nodiscard]] Status readback_cloth_positions(ecs::Entity entity,
                                                  std::vector<Float3>& out_world_positions);
    [[nodiscard]] Status readback_hair_guide_positions(ecs::Entity entity,
                                                       std::vector<Float3>& out_world_positions);

    [[nodiscard]] bool is_initialized() const noexcept { return initialized_; }
    [[nodiscard]] bool has_active_cloth() const noexcept { return gpu_stats_.active_cloth_entities > 0u; }
    [[nodiscard]] bool has_active_hair() const noexcept { return gpu_stats_.active_hair_entities > 0u; }
    [[nodiscard]] const ClothHairGpuStats& gpu_stats() const noexcept { return gpu_stats_; }

private:
    struct alignas(16) GpuClothCollider {
        Float4 center_a_radius{0.0f, 0.0f, 0.0f, 0.5f};
        Float4 center_b_margin{0.0f, 1.0f, 0.0f, 0.015f};
        Float4 normal_offset{0.0f, 1.0f, 0.0f, 0.0f};
        Float4 type_friction{0.0f, 0.45f, 0.0f, 0.0f};
    };
    static_assert(sizeof(GpuClothCollider) == 64);

    struct alignas(16) GpuClothParticle {
        Float4 pos_inv_mass{0.0f, 0.0f, 0.0f, 1.0f};
        Float4 prev_pos_pad{0.0f, 0.0f, 0.0f, 0.0f};
        Float4 vel_pad{0.0f, 0.0f, 0.0f, 0.0f};
        Float4 pin_target_bone{0.0f, 0.0f, 0.0f, 0.0f};
    };
    static_assert(sizeof(GpuClothParticle) == 64);

    struct alignas(16) GpuClothVertexMeta {
        Float4 local_pin_uv{0.0f, 0.0f, 0.0f, 0.0f};
        uint32_t tri_offset = 0u;
        uint32_t tri_count = 0u;
        uint32_t tether_anchor = UINT32_MAX;
        uint32_t tether_max_dist_bits = 0u;
    };
    static_assert(sizeof(GpuClothVertexMeta) == 32);

    struct alignas(16) GpuClothStretch {
        uint32_t i0 = 0u;
        uint32_t i1 = 0u;
        uint32_t active_flag = 1u;
        uint32_t pad0 = 0u;
        float rest_length = 0.0f;
        float compliance = 1e-5f;
        float lambda = 0.0f;
        float pad1 = 0.0f;
    };
    static_assert(sizeof(GpuClothStretch) == 32);

    struct alignas(16) GpuClothBend {
        uint32_t i0 = 0u;
        uint32_t i1 = 0u;
        uint32_t i2 = 0u;
        uint32_t i3 = 0u;
        float rest_angle = 0.0f;
        float compliance = 2e-3f;
        float lambda = 0.0f;
        float active_flag = 1.0f;
    };
    static_assert(sizeof(GpuClothBend) == 32);

    struct alignas(16) GpuClothTriangle {
        uint32_t i0 = 0u;
        uint32_t i1 = 0u;
        uint32_t i2 = 0u;
        uint32_t torn = 0u;
    };
    static_assert(sizeof(GpuClothTriangle) == 16);

    struct alignas(16) GpuClothSimUBO {
        Mat4 inv_entity_world{Mat4::identity()};
        Float4 gravity_dt{0.0f, -9.81f, 0.0f, 1.0f / 240.0f};
        Float4 wind_turb{0.0f, 0.0f, 0.0f, 0.0f};
        Float4 aero_params{0.35f, 0.22f, 0.995f, 0.0f};
        Float4 cloth_params{0.45f, 0.0025f, 0.03f, 1.85f};
        uint32_t counts0[4]{0u, 0u, 0u, 0u}; // vtx, tri, collider, stretch
        uint32_t counts1[4]{0u, 0u, 0u, 0u}; // dst_vtx_off, bend, bone_count, enable_tearing
    };
    static_assert(sizeof(GpuClothSimUBO) == 160);

    struct alignas(16) GpuHairGuidePoint {
        Float4 pos_seg{0.0f, 0.0f, 0.0f, 0.0f};
        Float4 prev_bend{0.0f, 0.0f, 0.0f, 0.0f};
        Float4 prev_frame_arc{0.0f, 0.0f, 0.0f, 0.0f};
        Float4 vel_pad{0.0f, 0.0f, 0.0f, 0.0f};
        Float4 rest_local_pad{0.0f, 0.0f, 0.0f, 0.0f};
    };
    static_assert(sizeof(GpuHairGuidePoint) == 80);

    struct alignas(16) GpuHairSimUBO {
        Mat4 scalp_world_matrix{Mat4::identity()};
        Float4 gravity_dt{0.0f, -9.81f, 0.0f, 1.0f / 240.0f};
        Float4 wind_turb{0.0f, 0.0f, 0.0f, 0.0f};
        Float4 xpbd_params{1e-6f, 4e-4f, 1.02f, 0.99f};
        Float4 strand_params{0.35f, 0.018f, 0.0025f, 0.0f};
        Float4 child_params{0.024f, 0.005f, 0.0f, 0.0f};
        uint32_t counts0[4]{0u, 0u, 0u, 0u}; // guide_cnt, pts, children_per, subdiv
        uint32_t counts1[4]{0u, 0u, 0u, 0u}; // colliders, seed, dst_ribbon_off, total_substeps
    };
    static_assert(sizeof(GpuHairSimUBO) == 176);

    struct alignas(16) GpuHairMaterial {
        Float4 root_color_roughness{0.16f, 0.07f, 0.03f, 0.32f};
        Float4 tip_color_az_roughness{0.44f, 0.21f, 0.08f, 0.35f};
        Float4 spec_params{-0.10472f, 1.35f, 0.90f, 0.55f};
        Float4 ao_params{0.35f, 0.0f, 0.0f, 0.0f};
    };
    static_assert(sizeof(GpuHairMaterial) == 64);

    struct ClothPushConstants {
        uint32_t phase = 0u;
        uint32_t batch_offset = 0u;
        uint32_t batch_count = 0u;
        float step_sim_time = 0.0f;
    };
    static_assert(sizeof(ClothPushConstants) == 16);

    struct HairPushConstants {
        uint32_t phase = 0u;
        uint32_t substeps = 0u;
        uint32_t solver_iterations = 4u;
        uint32_t pad0 = 0u;
    };
    static_assert(sizeof(HairPushConstants) == 16);

    struct HairDrawPushConstants {
        uint32_t base_vertex_offset = 0u;
        uint32_t points_per_strand = 0u;
        uint32_t material_idx = 0u;
        uint32_t strand_count = 0u;
    };
    static_assert(sizeof(HairDrawPushConstants) == 16);

    struct HairShadowPushConstants {
        Mat4 light_vp{Mat4::identity()};
        uint32_t base_vertex_offset = 0u;
        uint32_t points_per_strand = 0u;
        uint32_t strand_count = 0u;
        uint32_t pad0 = 0u;
    };
    static_assert(sizeof(HairShadowPushConstants) == 80);

    struct GpuClothEntity {
        rhi::GpuBuffer particle_buf{};
        rhi::GpuBuffer vtx_meta_buf{};
        rhi::GpuBuffer stretch_buf{};
        rhi::GpuBuffer bend_buf{};
        rhi::GpuBuffer triangle_buf{};
        rhi::GpuBuffer vtx_tri_idx_buf{};
        std::array<rhi::GpuBuffer, kMaxFramesInFlight> ubo_bufs{};
        std::array<rhi::GpuBuffer, kMaxFramesInFlight> collider_bufs{};
        std::array<rhi::GpuBuffer, kMaxFramesInFlight> bone_bufs{};
        std::array<uint32_t, kMaxFramesInFlight> bone_caps{0u, 0u};
        std::array<VkDescriptorSet, kMaxFramesInFlight> sim_sets{VK_NULL_HANDLE, VK_NULL_HANDLE};
        std::array<VkBuffer, kMaxFramesInFlight> bound_out_vtx_buf{VK_NULL_HANDLE, VK_NULL_HANDLE};

        std::vector<physics::ClothColorBatch> stretch_batches;
        std::vector<physics::ClothColorBatch> bend_batches;
        uint32_t vertex_count = 0u;
        uint32_t triangle_count = 0u;
        uint32_t stretch_count = 0u;
        uint32_t bend_count = 0u;
        uint64_t config_revision = UINT64_MAX;
        uint64_t gpu_state_revision = UINT64_MAX;
        float gpu_sim_time = 0.0f;
        uint64_t last_seen_frame = 0u;
    };

    struct GpuHairEntity {
        rhi::GpuBuffer guide_buf{};
        std::array<rhi::GpuBuffer, kMaxFramesInFlight> ubo_bufs{};
        std::array<rhi::GpuBuffer, kMaxFramesInFlight> collider_bufs{};
        std::array<VkDescriptorSet, kMaxFramesInFlight> sim_sets{VK_NULL_HANDLE, VK_NULL_HANDLE};
        std::array<VkBuffer, kMaxFramesInFlight> bound_ribbon_buf{VK_NULL_HANDLE, VK_NULL_HANDLE};

        uint32_t guide_count = 0u;
        uint32_t points_per_strand = 0u;
        uint32_t children_per_guide = 0u;
        uint32_t spline_subdivisions = 0u;
        uint64_t config_revision = UINT64_MAX;
        uint64_t gpu_state_revision = UINT64_MAX;
        float gpu_sim_time = 0.0f;
        uint64_t last_seen_frame = 0u;
    };

    struct ClothDispatchTask {
        uint64_t entity_packed = 0u;
        uint32_t total_substeps = 0u;
        uint32_t solver_iterations = 4u;
        float substep_dt = 1.0f / 240.0f;
        float sim_time_start = 0.0f;
        bool has_pin_updates = false;
        bool enable_self_collision = false;
        bool enable_tearing = false;
    };

    struct HairDispatchTask {
        uint64_t entity_packed = 0u;
        uint32_t total_substeps = 0u;
        uint32_t solver_iterations = 4u;
    };

    struct BufferCopyTask {
        VkBuffer src = VK_NULL_HANDLE;
        VkBuffer dst = VK_NULL_HANDLE;
        VkDeviceSize src_offset = 0u;
        VkDeviceSize dst_offset = 0u;
        VkDeviceSize size = 0u;
    };

    struct HairDrawBatch {
        uint32_t base_vertex_offset = 0u;
        uint32_t points_per_strand = 0u;
        uint32_t material_idx = 0u;
        uint32_t strand_count = 0u;
        bool cast_shadows = true;
    };

    struct SlotResources {
        rhi::GpuBuffer hair_ribbon_buf{};
        uint32_t hair_ribbon_cap = 0u;

        rhi::GpuBuffer hair_mat_buf{};
        uint32_t hair_mat_cap = 0u;

        rhi::GpuBuffer cpu_cloth_staging_buf{};
        uint32_t cpu_cloth_staging_cap = 0u;

        rhi::GpuBuffer cpu_hair_staging_buf{};
        uint32_t cpu_hair_staging_cap = 0u;

        VkDescriptorSet hair_draw_set = VK_NULL_HANDLE;

        std::vector<BufferCopyTask> cloth_cpu_copies;
        std::vector<BufferCopyTask> hair_cpu_copies;
        std::vector<ClothDispatchTask> cloth_gpu_tasks;
        std::vector<HairDispatchTask> hair_gpu_tasks;
        std::vector<HairDrawBatch> hair_draws;
    };

    [[nodiscard]] Status create_pipelines(const ClothHairRendererInit& info);
    [[nodiscard]] Status ensure_slot_hair_buffers(uint32_t slot, uint32_t need_ribbon_verts, uint32_t need_mats);
    [[nodiscard]] Status ensure_slot_cpu_cloth_staging(uint32_t slot, uint32_t need_verts);
    [[nodiscard]] Status ensure_slot_cpu_hair_staging(uint32_t slot, uint32_t need_verts);
    void write_slot_hair_draw_descriptor(uint32_t slot);

    [[nodiscard]] Status sync_cloth_entity(uint64_t entity_packed,
                                           const ecs::ClothComponent& comp,
                                           const physics::ClothSim& sim,
                                           const Mat4& entity_world_matrix,
                                           GpuClothEntity*& out_gpu,
                                           bool& out_just_synced);
    [[nodiscard]] Status sync_hair_entity(uint64_t entity_packed,
                                          const ecs::HairComponent& comp,
                                          const physics::HairSim& sim,
                                          GpuHairEntity*& out_gpu,
                                          bool& out_just_synced);

    void update_cloth_sim_descriptor(GpuClothEntity& g, uint32_t slot, VkBuffer out_vtx_buf);
    void update_hair_sim_descriptor(GpuHairEntity& g, uint32_t slot, VkBuffer out_ribbon_buf);

    void destroy_cloth_entity(GpuClothEntity& g) noexcept;
    void destroy_hair_entity(GpuHairEntity& g) noexcept;
    void destroy_slot(SlotResources& s) noexcept;

    [[nodiscard]] VkShaderModule create_shader_module(const uint32_t* words, size_t byte_size);

    rhi::VkContext* ctx_ = nullptr;
    VkDescriptorPool desc_pool_ = VK_NULL_HANDLE;
    VkDescriptorSetLayout cloth_sim_set_layout_ = VK_NULL_HANDLE;
    VkDescriptorSetLayout hair_sim_set_layout_ = VK_NULL_HANDLE;
    VkDescriptorSetLayout hair_draw_set_layout_ = VK_NULL_HANDLE;

    VkPipelineLayout cloth_sim_pipe_layout_ = VK_NULL_HANDLE;
    VkPipelineLayout hair_sim_pipe_layout_ = VK_NULL_HANDLE;
    VkPipelineLayout hair_draw_pipe_layout_ = VK_NULL_HANDLE;
    VkPipelineLayout hair_shadow_pipe_layout_ = VK_NULL_HANDLE;

    VkPipeline cloth_sim_pipeline_ = VK_NULL_HANDLE;
    VkPipeline hair_sim_pipeline_ = VK_NULL_HANDLE;
    VkPipeline hair_draw_base_pipeline_ = VK_NULL_HANDLE;
    VkPipeline hair_draw_nextgen_pipeline_ = VK_NULL_HANDLE;
    VkPipeline hair_shadow_pipeline_ = VK_NULL_HANDLE;

    std::array<SlotResources, kMaxFramesInFlight> slots_{};
    std::unordered_map<uint64_t, GpuClothEntity> cloth_entities_;
    std::unordered_map<uint64_t, GpuHairEntity> hair_entities_;
    std::vector<std::array<VkDescriptorSet, kMaxFramesInFlight>> free_cloth_sim_sets_;
    std::vector<std::array<VkDescriptorSet, kMaxFramesInFlight>> free_hair_sim_sets_;

    // Reusable CPU scratch buffers (avoid per-frame heap churn)
    std::vector<physics::ClothCollider> scratch_colliders_;
    std::vector<GpuClothCollider> scratch_gpu_colliders_;
    std::vector<Mat4> scratch_bones_;
    std::vector<assets::PackedVertex> scratch_cloth_verts_;
    std::vector<physics::HairRibbonVertex> scratch_hair_verts_;
    std::vector<GpuHairMaterial> scratch_hair_mats_;

    uint64_t prepare_epoch_ = 0u;
    ClothHairGpuStats gpu_stats_{};
    bool initialized_ = false;
};

} // namespace stratum::render
