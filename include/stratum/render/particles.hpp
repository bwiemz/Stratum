#pragma once

#include "stratum/core/error.hpp"
#include "stratum/core/math.hpp"
#include "stratum/ecs/entity.hpp"
#include "stratum/ecs/world.hpp"
#include "stratum/particles/particle_simulator.hpp"
#include "stratum/particles/particle_types.hpp"
#include "stratum/particles/vfx_graph.hpp"
#include "stratum/rhi/vk_abi.hpp"
#include "stratum/rhi/vk_device.hpp"

#include <array>
#include <cstdint>
#include <unordered_map>
#include <vector>

namespace stratum::render {

struct ParticleGpuStats {
    uint32_t gpu_particles_alive = 0u;
    uint32_t gpu_sub_emits_last_frame = 0u;
    uint64_t gpu_sub_emits_total = 0u;
    uint32_t active_emitters = 0u;
    uint32_t ribbon_verts = 0u;
    uint32_t vfx_mesh_particles = 0u;
    uint32_t vfx_billboards_uploaded = 0u;
};

struct ParticleRendererInit {
    rhi::VkContext* ctx = nullptr;
    VkDescriptorSetLayout bindless_set_layout = VK_NULL_HANDLE;
    VkDescriptorSet bindless_tex_set = VK_NULL_HANDLE;
    VkSampler depth_sampler = VK_NULL_HANDLE;
    VkImageView depth_view = VK_NULL_HANDLE;
    std::array<VkBuffer, 2> scene_ubo_buffers{};
    VkDeviceSize scene_ubo_size = 0;
};

// GPU compute particle simulator + soft depth-fade billboard & ribbon trail renderer
// owned by `Renderer` and executed inside `RenderGraph` after PBR/Transparent & before post-processing.
class ParticleRenderer {
public:
    static constexpr uint32_t kMaxFramesInFlight = 2u;

    ParticleRenderer() = default;
    ~ParticleRenderer() { shutdown(); }

    ParticleRenderer(const ParticleRenderer&) = delete;
    ParticleRenderer& operator=(const ParticleRenderer&) = delete;

    [[nodiscard]] Status init(const ParticleRendererInit& info);
    void shutdown() noexcept;

    // Updates depth view descriptor after swapchain/target resize.
    void update_depth_view(VkImageView depth_view);

    // Resets all GPU emitter slot allocations & ribbons (e.g. on scene unload/reload).
    void reset_emitters() noexcept;

    // Queues a deterministic immediate burst on a specific GPU emitter entity at `substep_index`.
    void trigger_burst(ecs::Entity entity, uint32_t count, uint32_t substep_index = 0u);

    // Prepares per-frame GPU compute dispatches, ribbon vertices, and draw batches.
    // `resolve_tex_slot` maps a texture asset ID to a bindless texture slot (or 0 for procedural soft glow).
    [[nodiscard]] Status prepare_frame(
        const ecs::World& world,
        uint32_t frame_slot,
        uint32_t fixed_steps,
        float fixed_dt,
        Vec3 world_gravity,
        Vec3 camera_pos,
        bool particles_enabled,
        const particles::ParticleSystemCpu* external_cpu_particles,
        const std::unordered_map<uint64_t, uint32_t>& asset_to_bindless_slot,
        bool& out_pool_resized,
        bool camera_relative = false,
        WorldCoord3 cam_world_m = WorldCoord3{0.0, 0.0, 0.0},
        WorldCoord3 world_origin_m = WorldCoord3{0.0, 0.0, 0.0});

    // Records GPU compute simulation dispatches (shaders/particles.comp) into `cmd`.
    void record_compute(VkCommandBuffer cmd, uint32_t frame_slot);

    // Records soft depth-fade billboard & ribbon trail draws (shaders/particle_billboard.{vert,frag})
    // into the active HDR color attachment `hdr_view`.
    void record_graphics(VkCommandBuffer cmd,
                         uint32_t frame_slot,
                         VkImageView hdr_view,
                         VkImageView reactive_view,
                         VkImageView transparency_view,
                         uint32_t width,
                         uint32_t height);

    // Non-stalling readback of the completed frame slot's GPU stats buffer.
    void readback_slot_stats(uint32_t frame_slot) noexcept;

    [[nodiscard]] VkBuffer pool_buffer() const noexcept { return particle_pool_buf_.buffer; }
    [[nodiscard]] VkDeviceSize pool_buffer_size() const noexcept { return particle_pool_buf_.size; }
    [[nodiscard]] const ParticleGpuStats& gpu_stats() const noexcept { return gpu_stats_; }
    [[nodiscard]] bool is_initialized() const noexcept { return initialized_; }

private:
    struct GpuEmitterState {
        ecs::Entity entity = ecs::Entity::null();
        std::string name;
        particles::ParticleEmitterDesc desc{};
        uint32_t base_slot = 0u;
        uint32_t parent_cap = 0u;
        uint32_t sub_slots = 0u;
        uint32_t total_slots = 0u;
        uint32_t ring_cursor = 0u;
        uint32_t tick_index = 0u;
        float spawn_accum = 0.0f;
        float burst_timer = 0.0f;
        bool initial_burst_done = false;
        bool needs_clear = true;
        uint64_t total_spawned = 0u;
        uint32_t pending_burst_count = 0u;
        uint64_t last_cpu_sub_emits = 0u;
        particles::RibbonTrail standalone_ribbon;
    };

    struct ComputeDispatchItem {
        uint32_t param_index = 0u;
        uint32_t group_count = 0u;
        uint32_t step_index = 0u;
    };

    struct ClearRange {
        VkDeviceSize byte_offset = 0;
        VkDeviceSize byte_size = 0;
    };

    struct UploadCopy {
        VkDeviceSize src_offset = 0;
        VkDeviceSize dst_offset = 0;
        VkDeviceSize byte_size = 0;
    };

    struct BillboardDrawItem {
        Mat4 emitter_model{Mat4::identity()};
        uint32_t base_slot = 0u;
        uint32_t slot_count = 0u;
        uint32_t tex_slot = 0u;
        uint32_t blend_mode = 0u;
        float soft_fade_dist = 0.4f;
        uint32_t local_space = 0u;
    };

    struct FrameData {
        rhi::GpuBuffer sim_params_buf{};
        uint32_t sim_params_cap = 0u;

        rhi::GpuBuffer ribbon_vtx_buf{};
        uint32_t ribbon_vtx_cap = 0u;

        rhi::GpuBuffer ribbon_idx_buf{};
        uint32_t ribbon_idx_cap = 0u;

        rhi::GpuBuffer cpu_upload_buf{};
        uint32_t cpu_upload_cap = 0u;

        rhi::GpuBuffer mesh_inst_buf{};
        uint32_t mesh_inst_cap = 0u;

        rhi::GpuBuffer stats_readback_buf{};
        bool stats_submitted = false;
        bool gpu_stats_copied = false;

        VkDescriptorSet sim_set = VK_NULL_HANDLE;
        VkDescriptorSet draw_set = VK_NULL_HANDLE;
        VkDescriptorSet mesh_set = VK_NULL_HANDLE;

        std::vector<particles::GpuEmitterSimParams> cpu_sim_params;
        std::vector<ComputeDispatchItem> dispatches;
        std::vector<ClearRange> clear_ranges;
        std::vector<UploadCopy> upload_copies;
        std::vector<BillboardDrawItem> alpha_billboards;
        std::vector<BillboardDrawItem> additive_billboards;
        uint32_t alpha_ribbon_first_index = 0u;
        uint32_t alpha_ribbon_index_count = 0u;
        uint32_t additive_ribbon_first_index = 0u;
        uint32_t additive_ribbon_index_count = 0u;
        uint32_t ribbon_verts_this_frame = 0u;
        uint32_t active_emitters_this_frame = 0u;
        uint32_t cpu_uploaded_alive = 0u;
        uint64_t cpu_uploaded_sub_emits = 0u;
        uint32_t mesh_inst_count = 0u;
        uint32_t vfx_billboard_count = 0u;
        bool has_any_draws = false;
    };

    [[nodiscard]] Status ensure_pool_capacity(uint32_t required_slots, bool& out_resized);
    [[nodiscard]] Status ensure_frame_buffers(FrameData& fd,
                                              uint32_t req_params,
                                              uint32_t req_ribbon_verts,
                                              uint32_t req_ribbon_indices,
                                              uint32_t req_cpu_upload_particles = 0u,
                                              uint32_t req_mesh_instances = 0u);
    void write_descriptors(uint32_t slot);

    rhi::VkContext* ctx_ = nullptr;
    VkDescriptorSetLayout bindless_set_layout_ = VK_NULL_HANDLE;
    VkDescriptorSet bindless_tex_set_ = VK_NULL_HANDLE;
    VkSampler depth_sampler_ = VK_NULL_HANDLE;
    VkImageView depth_view_ = VK_NULL_HANDLE;
    std::array<VkBuffer, kMaxFramesInFlight> scene_ubo_buffers_{};
    VkDeviceSize scene_ubo_size_ = 0;

    VkDescriptorPool desc_pool_ = VK_NULL_HANDLE;
    VkDescriptorSetLayout sim_set_layout_ = VK_NULL_HANDLE;
    VkDescriptorSetLayout draw_set_layout_ = VK_NULL_HANDLE;
    VkDescriptorSetLayout mesh_set_layout_ = VK_NULL_HANDLE;
    VkPipelineLayout sim_pipe_layout_ = VK_NULL_HANDLE;
    VkPipelineLayout draw_pipe_layout_ = VK_NULL_HANDLE;
    VkPipelineLayout mesh_pipe_layout_ = VK_NULL_HANDLE;
    VkPipeline sim_pipeline_ = VK_NULL_HANDLE;
    VkPipeline additive_pipeline_ = VK_NULL_HANDLE;
    VkPipeline alpha_pipeline_ = VK_NULL_HANDLE;
    VkPipeline mesh_pipeline_ = VK_NULL_HANDLE;

    rhi::GpuBuffer shard_vtx_buf_{};
    rhi::GpuBuffer shard_idx_buf_{};
    uint32_t shard_index_count_ = 0u;

    rhi::GpuBuffer particle_pool_buf_{};
    uint32_t particle_pool_capacity_ = 0u;
    rhi::GpuBuffer stats_buf_{};

    struct QueuedBurst {
        ecs::Entity entity = ecs::Entity::null();
        uint32_t count = 0u;
        uint32_t substep_index = 0u;
    };

    std::array<FrameData, kMaxFramesInFlight> frames_{};
    std::vector<GpuEmitterState> emitters_;
    std::vector<QueuedBurst> queued_bursts_;
    particles::ParticleSystemCpu standalone_cpu_sim_;

    // Reusable ribbon staging vectors (tracked under MemoryTag::Particles)
    particles::ParticleVec<particles::RibbonVertex> add_rib_verts_;
    particles::ParticleVec<uint32_t> add_rib_indices_;
    particles::ParticleVec<particles::RibbonVertex> alpha_rib_verts_;
    particles::ParticleVec<uint32_t> alpha_rib_indices_;
    particles::ParticleVec<particles::VfxMeshParticleInstance> vfx_mesh_staging_;
    particles::ParticleVec<particles::GpuParticle> vfx_bb_staging_;

    ParticleGpuStats gpu_stats_{};
    bool initialized_ = false;
};

} // namespace stratum::render
