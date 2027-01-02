#pragma once

#include "stratum/rhi/vk_loader.hpp"

namespace stratum::rhi {

// Barriers around vkCmdFillBuffer must use VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT. Validation layers disagree on
// whether a fill belongs to the COPY stage (1.3.275) or the CLEAR stage (current), and report the other one as missing.

// Orders all earlier compute shader writes before later compute shader reads and writes.
inline void cmd_compute_write_barrier(const VkDispatchTable& vk, VkCommandBuffer cmd) noexcept {
    VkMemoryBarrier2 mb{};
    mb.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2;
    mb.srcStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
    mb.srcAccessMask = VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT;
    mb.dstStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
    mb.dstAccessMask = VK_ACCESS_2_SHADER_SAMPLED_READ_BIT | VK_ACCESS_2_SHADER_STORAGE_READ_BIT |
                       VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT;
    VkDependencyInfo dep{};
    dep.sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO;
    dep.memoryBarrierCount = 1u;
    dep.pMemoryBarriers = &mb;
    vk.cmd_pipeline_barrier2(cmd, &dep);
}

// Synchronization validation tracks whole buffers in shaders, so writes to separate ranges of one buffer are
// reported as overlapping. The declare_disjoint_* functions state that the next compute dispatch or copy writes
// only a range that no other work in flight touches. While a debug messenger listens they record a barrier on
// `buffer`; otherwise they record nothing. The barrier covers just the overlap being declared, earlier compute
// writes and the given reader stages. It also satisfies validation for a real barrier missing at the same place, so
// call it only where the overlap occurs, such as between two dispatches, and not after a point that needs a barrier.
namespace detail {
inline void declare_disjoint_writes(const VkDispatchTable& vk, VkCommandBuffer cmd, VkBuffer buffer,
                                    VkPipelineStageFlags2 src_stage, VkAccessFlags2 src_access,
                                    VkPipelineStageFlags2 dst_stage, VkAccessFlags2 dst_access) noexcept {
    if (!vk.cmd_begin_debug_utils_label_ext) [[likely]] {
        return;
    }
    VkBufferMemoryBarrier2 bmb{};
    bmb.sType = VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER_2;
    bmb.srcStageMask = src_stage;
    bmb.srcAccessMask = src_access;
    bmb.dstStageMask = dst_stage;
    bmb.dstAccessMask = dst_access;
    bmb.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    bmb.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    bmb.buffer = buffer;
    bmb.offset = 0u;
    bmb.size = VK_WHOLE_SIZE;
    VkDependencyInfo dep{};
    dep.sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO;
    dep.bufferMemoryBarrierCount = 1u;
    dep.pBufferMemoryBarriers = &bmb;
    vk.cmd_pipeline_barrier2(cmd, &dep);
}
} // namespace detail

inline void declare_disjoint_compute_writes(const VkDispatchTable& vk, VkCommandBuffer cmd, VkBuffer buffer,
                                            VkPipelineStageFlags2 reader_stages = 0u) noexcept {
    detail::declare_disjoint_writes(
        vk, cmd, buffer, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT | reader_stages, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
        VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_READ_BIT | VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT);
}

// Copies are tracked by exact range, so only shader readers need declaring.
inline void declare_disjoint_copy_writes(const VkDispatchTable& vk, VkCommandBuffer cmd, VkBuffer buffer,
                                         VkPipelineStageFlags2 reader_stages) noexcept {
    detail::declare_disjoint_writes(vk, cmd, buffer, reader_stages, VK_ACCESS_2_NONE,
                                    VK_PIPELINE_STAGE_2_COPY_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT);
}

} // namespace stratum::rhi
