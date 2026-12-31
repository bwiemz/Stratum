#pragma once

#include "stratum/core/error.hpp"
#include "stratum/core/large_world_coords.hpp"
#include "stratum/core/math.hpp"
#include "stratum/ecs/entity.hpp"
#include "stratum/ecs/world.hpp"
#include "stratum/rhi/vk_abi.hpp"
#include "stratum/rhi/debug_view.hpp"
#include "stratum/rhi/vk_device.hpp"
#include "stratum/terrain/terrain_data.hpp"
#include "stratum/terrain/terrain_lod.hpp"

#include <array>
#include <cstdint>
#include <unordered_map>
#include <vector>

namespace stratum::render {

struct TerrainGpuStats {
    uint32_t terrain_count = 0u;
    uint32_t active_chunks = 0u;
    uint32_t active_lod_levels = 0u;
    uint32_t total_triangles = 0u;
    uint64_t upload_count = 0u;
};

struct TerrainRendererInit {
    rhi::VkContext* ctx = nullptr;
    VkDescriptorSetLayout pbr_nextgen_set_layout = VK_NULL_HANDLE;
    VkDescriptorSetLayout bindless_set_layout = VK_NULL_HANDLE;
    VkFormat hdr_format = VK_FORMAT_R16G16B16A16_SFLOAT;
    VkFormat velocity_format = VK_FORMAT_R16G16_SFLOAT;
    VkFormat normal_roughness_format = VK_FORMAT_R8G8B8A8_UNORM;
    VkFormat depth_format = VK_FORMAT_D32_SFLOAT;
};

// Vulkan CDLOD multi-layer splatmap PBR terrain renderer owned by `Renderer`.
// Reuses `Renderer`'s Set 0 (`pbr_nextgen_set`: SceneUBO + CSM + Clustered Lights + IBL + Fog)
// and Set 1 (`bindless_tex_set`), adding only a compact Set 2 `TerrainUBO` per terrain entity.
class TerrainRenderer {
public:
    static constexpr uint32_t kMaxFramesInFlight = 2u;

    TerrainRenderer() = default;
    ~TerrainRenderer() { shutdown(); }

    TerrainRenderer(const TerrainRenderer&) = delete;
    TerrainRenderer& operator=(const TerrainRenderer&) = delete;

    [[nodiscard]] Status init(const TerrainRendererInit& info);
    void shutdown() noexcept;
    void reset_terrains() noexcept;

    // Syncs ECS TerrainComponents, performs CDLOD quadtree chunk selection from `camera_pos`,
    // and uploads dirty/reselected crack-free chunk vertex+index buffers to GPU.
    [[nodiscard]] Status prepare_frame(
        const ecs::World& world,
        uint32_t frame_slot,
        Vec3 camera_pos,
        const std::unordered_map<uint64_t, uint32_t>& asset_to_bindless_slot,
        bool camera_relative = false,
        WorldCoord3 cam_world_m = WorldCoord3::zero(),
        WorldCoord3 world_origin_m = WorldCoord3::zero());

    // Records terrain depth draws into active Shadow or CSM dynamic rendering pass.
    void record_shadow_draws(VkCommandBuffer cmd,
                             uint32_t frame_slot,
                             const Mat4& light_vp,
                             uint32_t target_width,
                             uint32_t target_height);

    // Records multi-layer splatmap PBR terrain draws inside the active PBR dynamic rendering pass.
    void record_pbr_draws(VkCommandBuffer cmd,
                          uint32_t frame_slot,
                          VkDescriptorSet pbr_nextgen_set,
                          VkDescriptorSet bindless_tex_set,
                          bool nextgen_pbr,
                          uint32_t target_width,
                          uint32_t target_height,
                          rhi::DebugViewMode debug_mode = rhi::DebugViewMode::Lit);

    [[nodiscard]] bool is_initialized() const noexcept { return initialized_; }
    [[nodiscard]] bool has_active_terrains() const noexcept { return gpu_stats_.active_chunks > 0u; }
    [[nodiscard]] const TerrainGpuStats& gpu_stats() const noexcept { return gpu_stats_; }
    [[nodiscard]] uint32_t descriptor_pool_count() const noexcept {
        return static_cast<uint32_t>(desc_pools_.size());
    }

private:
    struct alignas(16) GpuTerrainUbo {
        Mat4 model{Mat4::identity()};
        Float4 layer_albedo[4]{};
        Float4 layer_pbr[4]{}; // roughness, metallic, tiling, float(bindless_slot)
    };
    static_assert(sizeof(GpuTerrainUbo) == 192);

    struct SlotMeshBuffers {
        rhi::GpuBuffer vtx_buf{};
        rhi::GpuBuffer idx_buf{};
        rhi::GpuBuffer ubo_buf{};
        VkDescriptorSet ubo_set = VK_NULL_HANDLE;
        uint32_t vtx_capacity = 0u;
        uint32_t idx_capacity = 0u;
        uint32_t index_count = 0u;
        uint64_t uploaded_hash = 0u;
    };

    struct TerrainEntityGpu {
        ecs::Entity entity = ecs::Entity::null();
        terrain::TerrainQuadtree quadtree;
        std::array<SlotMeshBuffers, kMaxFramesInFlight> slots{};
        std::vector<terrain::TerrainChunkDesc> cached_chunks;
        terrain::TerrainLodSelectionStats cached_lod_stats{};
        terrain::detail::TerrainVector<terrain::TerrainVertex> merged_verts;
        terrain::detail::TerrainVector<uint32_t> merged_indices;
        uint64_t mesh_version_hash = 0u;
        uint64_t last_data_revision = 0u;
        const terrain::TerrainData* last_data_ptr = nullptr;
        Vec3 last_cam_local{1e9f, 1e9f, 1e9f};
        Vec3 world_origin{0.0f, 0.0f, 0.0f};
        uint32_t cached_lod_max_depth = 0u;
        uint32_t cached_leaf_cells = 0u;
        float cached_lod_dist_scale = 0.0f;
        float cached_geom_err_thresh = 0.0f;
        float cached_skirt_depth = 0.0f;
        bool visible = true;
        bool cast_shadows = true;
        bool alive_this_frame = false;
    };

    struct DeferredTerrainDestroy {
        std::array<SlotMeshBuffers, kMaxFramesInFlight> slots{};
        uint64_t retire_at_frame = 0ULL;
    };

    void destroy_slot_buffers(SlotMeshBuffers& sb) noexcept;
    void destroy_terrain_entry(TerrainEntityGpu& entry) noexcept;
    void flush_deferred_destroys(bool force_all) noexcept;
    [[nodiscard]] Status allocate_descriptor_pool_chunk();
    [[nodiscard]] Status ensure_slot_buffers(SlotMeshBuffers& sb,
                                             uint32_t need_verts,
                                             uint32_t need_indices);

    rhi::VkContext* ctx_ = nullptr;
    std::vector<VkDescriptorPool> desc_pools_;
    VkDescriptorSetLayout terrain_ubo_set_layout_ = VK_NULL_HANDLE;
    VkPipelineLayout terrain_pipe_layout_ = VK_NULL_HANDLE;
    VkPipelineLayout shadow_pipe_layout_ = VK_NULL_HANDLE;
    VkPipeline terrain_base_pipeline_ = VK_NULL_HANDLE;
    VkPipeline terrain_base_wireframe_pipeline_ = VK_NULL_HANDLE;
    VkPipeline terrain_base_overdraw_pipeline_ = VK_NULL_HANDLE;
    VkPipeline terrain_nextgen_pipeline_ = VK_NULL_HANDLE;
    VkPipeline terrain_nextgen_wireframe_pipeline_ = VK_NULL_HANDLE;
    VkPipeline terrain_nextgen_overdraw_pipeline_ = VK_NULL_HANDLE;
    VkPipeline terrain_shadow_pipeline_ = VK_NULL_HANDLE;

    std::unordered_map<uint64_t, TerrainEntityGpu> terrains_;
    std::vector<DeferredTerrainDestroy> deferred_destroys_;
    std::vector<VkDescriptorSet> free_ubo_sets_;
    terrain::TerrainChunkMesh chunk_scratch_{};
    TerrainGpuStats gpu_stats_{};
    uint64_t frame_counter_ = 0ULL;
    bool initialized_ = false;
};

} // namespace stratum::render
