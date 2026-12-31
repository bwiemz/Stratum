#pragma once

#include "stratum/core/error.hpp"
#include "stratum/core/large_world_coords.hpp"
#include "stratum/core/math.hpp"
#include "stratum/ecs/world.hpp"
#include "stratum/rhi/vk_abi.hpp"
#include "stratum/rhi/debug_view.hpp"
#include "stratum/rhi/vk_device.hpp"
#include "stratum/terrain/foliage.hpp"

#include <array>
#include <cstdint>
#include <span>
#include <unordered_map>
#include <vector>

namespace stratum::render {

struct GpuMeshDesc;

struct FoliageGpuStats {
    uint32_t entity_count = 0u;
    uint32_t layer_count = 0u;
    uint32_t total_instances = 0u;
    uint32_t visible_instances = 0u;
    uint32_t shadow_visible_instances = 0u;
    uint64_t upload_count = 0u;
};

struct FoliageRendererInit {
    rhi::VkContext* ctx = nullptr;
    VkDescriptorSetLayout pbr_nextgen_set_layout = VK_NULL_HANDLE;
    VkDescriptorSetLayout bindless_set_layout = VK_NULL_HANDLE;
    std::array<VkBuffer, 2> scene_ubo_buffers{VK_NULL_HANDLE, VK_NULL_HANDLE};
    VkDeviceSize scene_ubo_size = 0u;
    VkFormat hdr_format = VK_FORMAT_R16G16B16A16_SFLOAT;
    VkFormat velocity_format = VK_FORMAT_R16G16_SFLOAT;
    VkFormat normal_roughness_format = VK_FORMAT_R8G8B8A8_UNORM;
    VkFormat depth_format = VK_FORMAT_D32_SFLOAT;
};

// GPU compute-culled, vkCmdDrawIndexedIndirectCount instanced foliage renderer with organic wind sway.
// Reuses Renderer's unified vertex/index buffers, Set 0 (SceneUBO + CSM + Clustered Lights + IBL + Fog),
// and Set 1 (bindless textures) with zero CPU per-instance draw loops.
class FoliageRenderer {
public:
    static constexpr uint32_t kMaxFramesInFlight = 2u;

    FoliageRenderer() = default;
    ~FoliageRenderer() { shutdown(); }

    FoliageRenderer(const FoliageRenderer&) = delete;
    FoliageRenderer& operator=(const FoliageRenderer&) = delete;

    [[nodiscard]] Status init(const FoliageRendererInit& info);
    void shutdown() noexcept;
    void reset_foliage() noexcept;

    // P2 Rank 17: Interactive foliage bending / trampling stamps pushed from EnvironmentInteractionSystem.
    void set_bend_stamps(std::span<const terrain::FoliageBendInteract> stamps);
    void clear_bend_stamps() noexcept { bend_stamps_.clear(); }
    [[nodiscard]] uint32_t active_bend_stamp_count() const noexcept {
        return static_cast<uint32_t>(bend_stamps_.size());
    }

    [[nodiscard]] Status prepare_frame(
        const ecs::World& world,
        uint32_t frame_slot,
        float shader_time_sec,
        const std::unordered_map<uint64_t, uint32_t>& asset_to_gpu_mesh,
        std::span<const GpuMeshDesc> gpu_mesh_descs,
        const std::unordered_map<uint64_t, uint32_t>& asset_to_bindless_slot,
        bool camera_relative = false,
        WorldCoord3 cam_world_m = WorldCoord3::zero(),
        WorldCoord3 world_origin_m = WorldCoord3::zero());

    // Dispatches foliage_cull.comp (frustum + distance culling -> indirect count buffers) with barriers.
    void record_cull(VkCommandBuffer cmd,
                     uint32_t frame_slot,
                     bool csm_active,
                     bool sun_cast_shadows);

    // Records single-call vkCmdDrawIndexedIndirectCount shadow draws (supports single shadow & CSM).
    void record_shadow_draws(VkCommandBuffer cmd,
                             uint32_t frame_slot,
                             VkBuffer vertex_buf,
                             VkBuffer index_buf,
                             const Mat4& light_vp,
                             uint32_t target_width,
                             uint32_t target_height);

    // Records single-call vkCmdDrawIndexedIndirectCount PBR draws inside active PBR pass.
    void record_pbr_draws(VkCommandBuffer cmd,
                          uint32_t frame_slot,
                          VkBuffer vertex_buf,
                          VkBuffer index_buf,
                          VkDescriptorSet pbr_nextgen_set,
                          VkDescriptorSet bindless_tex_set,
                          bool nextgen_pbr,
                          uint32_t target_width,
                          uint32_t target_height,
                          rhi::DebugViewMode debug_mode = rhi::DebugViewMode::Lit);

    // Copies GPU indirect draw counts into host-visible readback buffer for exact stats.
    void record_count_readback(VkCommandBuffer cmd, uint32_t frame_slot);
    void readback_slot_stats(uint32_t frame_slot) noexcept;

    [[nodiscard]] bool is_initialized() const noexcept { return initialized_; }
    [[nodiscard]] bool has_active_foliage() const noexcept { return gpu_stats_.total_instances > 0u; }
    [[nodiscard]] const FoliageGpuStats& gpu_stats() const noexcept { return gpu_stats_; }

private:
    struct alignas(16) GpuFoliageInstance {
        float model_rows[12]{};
        uint32_t layer_idx = 0u;
        uint32_t color_rgba8 = 0xFFFFFFFFu;
        float wind_phase = 0.0f;
        float cull_radius = 1.0f;
    };
    static_assert(sizeof(GpuFoliageInstance) == 64);

    struct alignas(16) GpuFoliageLayer {
        Float4 albedo{0.24f, 0.50f, 0.17f, 1.0f};
        Float4 pbr_wind{0.78f, 0.0f, 0.18f, 1.6f};
        Float4 cull_params{8100.0f, 0.5f, 1.0f, 1.0f};
        Float4 local_sphere{0.0f, 0.5f, 0.0f, 1.0f};
        uint32_t index_offset = 0u;
        uint32_t index_count = 0u;
        int32_t vertex_offset = 0;
        uint32_t tex_slot = 0u;
    };
    static_assert(sizeof(GpuFoliageLayer) == 80);

    struct SlotBuffers {
        rhi::GpuBuffer instance_buf{};
        rhi::GpuBuffer layer_buf{};
        rhi::GpuBuffer main_indirect_buf{};
        rhi::GpuBuffer main_visible_buf{};
        rhi::GpuBuffer shadow_indirect_buf{};
        rhi::GpuBuffer shadow_visible_buf{};
        rhi::GpuBuffer count_buf{};
        rhi::GpuBuffer count_readback_buf{};

        VkDescriptorSet cull_set = VK_NULL_HANDLE;
        VkDescriptorSet draw_set = VK_NULL_HANDLE;
        VkDescriptorSet shadow_draw_set = VK_NULL_HANDLE;

        uint32_t instance_capacity = 0u;
        uint32_t layer_capacity = 0u;
        uint32_t submitted_instances = 0u;
        uint32_t submitted_layers = 0u;
        uint64_t uploaded_hash = 0u;
        float submitted_time_sec = 0.0f;
        float submitted_prev_time_sec = 0.0f;
        bool has_submitted = false;
    };

    [[nodiscard]] Status ensure_slot_capacity(uint32_t slot,
                                              uint32_t need_instances,
                                              uint32_t need_layers);
    void write_slot_descriptors(uint32_t slot);
    void destroy_slot(SlotBuffers& sb) noexcept;

    rhi::VkContext* ctx_ = nullptr;
    std::array<VkBuffer, kMaxFramesInFlight> scene_ubo_buffers_{VK_NULL_HANDLE, VK_NULL_HANDLE};
    VkDeviceSize scene_ubo_size_ = 0u;

    VkDescriptorPool desc_pool_ = VK_NULL_HANDLE;
    VkDescriptorSetLayout cull_set_layout_ = VK_NULL_HANDLE;
    VkDescriptorSetLayout draw_set_layout_ = VK_NULL_HANDLE;

    VkPipelineLayout cull_pipe_layout_ = VK_NULL_HANDLE;
    VkPipelineLayout draw_pipe_layout_ = VK_NULL_HANDLE;
    VkPipelineLayout shadow_pipe_layout_ = VK_NULL_HANDLE;

    VkPipeline cull_pipeline_ = VK_NULL_HANDLE;
    VkPipeline draw_base_pipeline_ = VK_NULL_HANDLE;
    VkPipeline draw_base_wireframe_pipeline_ = VK_NULL_HANDLE;
    VkPipeline draw_base_overdraw_pipeline_ = VK_NULL_HANDLE;
    VkPipeline draw_nextgen_pipeline_ = VK_NULL_HANDLE;
    VkPipeline draw_nextgen_wireframe_pipeline_ = VK_NULL_HANDLE;
    VkPipeline draw_nextgen_overdraw_pipeline_ = VK_NULL_HANDLE;
    VkPipeline shadow_pipeline_ = VK_NULL_HANDLE;

    std::array<SlotBuffers, kMaxFramesInFlight> slots_{};
    terrain::detail::TerrainVector<GpuFoliageInstance> cpu_instances_;
    terrain::detail::TerrainVector<GpuFoliageLayer> cpu_layers_;
    terrain::detail::TerrainVector<terrain::FoliageBendInteract> bend_stamps_;
    uint64_t cpu_version_hash_ = 0u;
    float prev_shader_time_sec_ = 0.0f;
    bool has_prev_time_ = false;
    FoliageGpuStats gpu_stats_{};
    bool initialized_ = false;
};

} // namespace stratum::render
