#pragma once

#include "stratum/animation/gltf_skin.hpp"
#include "stratum/animation/skeleton.hpp"
#include "stratum/core/error.hpp"
#include "stratum/core/math.hpp"
#include "stratum/rhi/vk_abi.hpp"
#include "stratum/rhi/vk_device.hpp"

#include <array>
#include <cstdint>
#include <span>
#include <unordered_map>
#include <vector>

namespace stratum::animation {

class GpuSkinningSystem {
public:
    static constexpr uint32_t kMaxFramesInFlight = 2;
    static constexpr uint32_t kDefaultPaletteCapacity = 4096;     // Mat4s per frame slot (256 KiB)
    static constexpr uint32_t kDefaultMorphWeightCapacity = 1024; // floats per frame slot (4 KiB)

    GpuSkinningSystem() = default;
    ~GpuSkinningSystem();

    GpuSkinningSystem(const GpuSkinningSystem&) = delete;
    GpuSkinningSystem& operator=(const GpuSkinningSystem&) = delete;

    [[nodiscard]] Status init(rhi::VkContext& ctx);
    void shutdown() noexcept;

    [[nodiscard]] bool is_initialized() const noexcept { return initialized_; }
    [[nodiscard]] uint32_t descriptor_pool_count() const noexcept {
        return static_cast<uint32_t>(desc_pools_.size());
    }

    // Uploads device-local rest-pose SkinnedVertex buffer and optional target-major MorphTargetData SSBO.
    [[nodiscard]] Status upload_rest_mesh(uint64_t asset_id,
                                          std::span<const SkinnedVertex> vertices,
                                          const MorphTargetData* morph_targets = nullptr);
    void release_rest_mesh(uint64_t asset_id) noexcept;
    [[nodiscard]] uint32_t rest_vertex_count(uint64_t asset_id) const noexcept;
    [[nodiscard]] uint32_t rest_morph_target_count(uint64_t asset_id) const noexcept;

    // Resets per-frame palette & morph weight cursors and ensures capacity before recording frame dispatches.
    [[nodiscard]] Status begin_frame(uint32_t frame_slot,
                                     uint32_t min_palette_matrices = 0,
                                     uint32_t min_morph_weights = 0);

    // Retires any cached descriptor sets referencing a destroyed/reallocated destination buffer
    // into the frame-fenced retirement queue so they are safely recycled after kMaxFramesInFlight
    // frames (preventing both descriptor leaks and Vulkan VkBuffer handle-reuse hazards).
    void invalidate_dst_buffer(VkBuffer dst_buf) noexcept;

    // Records skinning (+ optional weighted morph target) compute dispatch transforming rest vertices
    // into (dst_buf, dst_byte_offset) as PackedVertex elements.
    // Pass a monotonically increasing non-zero `dst_buf_generation` whenever the caller reallocates
    // `dst_buf` to automatically retire stale descriptor sets even across VkBuffer handle reuse.
    [[nodiscard]] Status dispatch(VkCommandBuffer cmd,
                                  uint32_t frame_slot,
                                  uint64_t asset_id,
                                  std::span<const Mat4> skin_matrices,
                                  VkBuffer dst_buf,
                                  VkDeviceSize dst_byte_offset = 0,
                                  std::span<const float> morph_weights = {},
                                  uint64_t dst_buf_generation = 0ULL);

    // Convenience barrier helper for standalone callers reading dst_buf after dispatch in the same cmd.
    void insert_post_skinning_barrier(VkCommandBuffer cmd,
                                      VkBuffer dst_buf,
                                      VkDeviceSize offset = 0,
                                      VkDeviceSize size = VK_WHOLE_SIZE,
                                      VkPipelineStageFlags2 dst_stage = VK_PIPELINE_STAGE_2_VERTEX_INPUT_BIT | VK_PIPELINE_STAGE_2_COPY_BIT,
                                      VkAccessFlags2 dst_access = VK_ACCESS_2_VERTEX_ATTRIBUTE_READ_BIT | VK_ACCESS_2_TRANSFER_READ_BIT) const noexcept;

private:
    struct RestMeshGpu {
        rhi::GpuBuffer buffer{};
        rhi::GpuBuffer morph_buf{};
        uint32_t vertex_count = 0;
        uint32_t morph_target_count = 0;
    };

    struct FramePalette {
        rhi::GpuBuffer palette_buf{};
        uint32_t capacity = 0;
        uint32_t cursor = 0;

        rhi::GpuBuffer morph_weight_buf{};
        uint32_t morph_capacity = 0;
        uint32_t morph_cursor = 0;
    };

    struct DescKey {
        uint32_t frame_slot = 0;
        VkBuffer rest_buf = VK_NULL_HANDLE;
        VkBuffer palette_buf = VK_NULL_HANDLE;
        VkBuffer dst_buf = VK_NULL_HANDLE;
        VkDeviceSize dst_bind_offset = 0;
        VkBuffer morph_buf = VK_NULL_HANDLE;
        VkBuffer morph_weight_buf = VK_NULL_HANDLE;
        uint64_t dst_buf_generation = 0ULL;

        bool operator==(const DescKey&) const = default;
    };

    struct DescKeyHash {
        size_t operator()(const DescKey& k) const noexcept;
    };

    [[nodiscard]] Status ensure_palette_capacity(uint32_t frame_slot, uint32_t min_matrices);
    [[nodiscard]] Status ensure_morph_weight_capacity(uint32_t frame_slot, uint32_t min_weights);
    [[nodiscard]] Result<uint32_t> push_palette(uint32_t frame_slot, std::span<const Mat4> matrices);
    [[nodiscard]] Result<uint32_t> push_morph_weights(uint32_t frame_slot, std::span<const float> weights, uint32_t target_count);
    [[nodiscard]] Result<VkDescriptorSet> acquire_descriptor_set(const DescKey& key);
    [[nodiscard]] Status allocate_descriptor_pool();

    rhi::VkContext* ctx_ = nullptr;
    VkDescriptorSetLayout set_layout_ = VK_NULL_HANDLE;
    VkPipelineLayout pipe_layout_ = VK_NULL_HANDLE;
    VkPipeline pipeline_ = VK_NULL_HANDLE;

    rhi::GpuBuffer dummy_morph_buf_{};

    struct RetiredDescSet {
        VkDescriptorSet set = VK_NULL_HANDLE;
        uint64_t retire_at_frame = 0ULL;
    };

    std::vector<VkDescriptorPool> desc_pools_;
    uint32_t current_pool_remaining_ = 0;
    std::unordered_map<DescKey, VkDescriptorSet, DescKeyHash> desc_cache_;
    std::vector<VkDescriptorSet> free_desc_sets_;
    std::vector<RetiredDescSet> retired_desc_sets_;
    uint64_t frame_counter_ = 0ULL;

    std::unordered_map<uint64_t, RestMeshGpu> rest_meshes_;
    std::array<FramePalette, kMaxFramesInFlight> frames_{};
    bool initialized_ = false;
};

} // namespace stratum::animation
