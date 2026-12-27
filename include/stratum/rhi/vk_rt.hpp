#pragma once

#include "stratum/core/error.hpp"
#include "stratum/render/rt_core.hpp"
#include "stratum/rhi/vk_abi.hpp"
#include "stratum/rhi/vk_device.hpp"

#include <cstdint>
#include <span>

namespace stratum::rhi {

// ============================================================================
// Rank 29 Vulkan Ray Tracing RHI Helpers (BLAS, TLAS, SBT)
// ============================================================================

struct GpuAccelerationStructure {
    VkAccelerationStructureKHR handle = VK_NULL_HANDLE;
    GpuBuffer storage_buf{};
    VkDeviceAddress device_address = 0ULL;
    VkDeviceSize size = 0ULL;
    VkDeviceSize build_scratch_size = 0ULL;
    VkDeviceSize update_scratch_size = 0ULL;
    uint32_t max_primitives = 0u;
    bool allow_update = false;

    [[nodiscard]] bool is_valid() const noexcept {
        return handle != VK_NULL_HANDLE && storage_buf.is_valid() && device_address != 0ULL;
    }
};

struct RtBlasBuildDesc {
    VkDeviceAddress vertex_address = 0ULL;
    VkDeviceSize vertex_stride = 24ULL;
    uint32_t max_vertex = 0u;
    VkFormat vertex_format = VK_FORMAT_R32G32B32_SFLOAT;
    VkDeviceAddress index_address = 0ULL;
    VkIndexType index_type = VK_INDEX_TYPE_UINT32;
    uint32_t primitive_count = 0u;
    uint32_t first_vertex = 0u;
    uint32_t primitive_offset_bytes = 0u;
    bool opaque = true;
    bool allow_update = false;
    bool allow_compaction = true;
    bool prefer_fast_trace = true;
};

struct GpuSbt {
    GpuBuffer buffer{};
    VkStridedDeviceAddressRegionKHR raygen_region{};
    VkStridedDeviceAddressRegionKHR miss_region{};
    VkStridedDeviceAddressRegionKHR hit_region{};
    VkStridedDeviceAddressRegionKHR callable_region{};
    render::SbtLayoutInfo layout{};

    [[nodiscard]] bool is_valid() const noexcept {
        return buffer.is_valid() && layout.valid && raygen_region.deviceAddress != 0ULL;
    }
};

// Queries BLAS build/update sizes and creates backing buffer + VkAccelerationStructureKHR.
[[nodiscard]] Status allocate_blas(VkContext& ctx,
                                   const RtBlasBuildDesc& desc,
                                   GpuAccelerationStructure& out_blas);

// Builds a static (optionally compacted) or updatable BLAS synchronously via immediate_submit.
[[nodiscard]] Status build_blas_immediate(VkContext& ctx,
                                          const RtBlasBuildDesc& desc,
                                          GpuAccelerationStructure& out_blas,
                                          uint64_t* out_uncompacted_bytes = nullptr);

// Records an in-frame BLAS build (is_update=false) or UPDATE_KHR refit (is_update=true) into `cmd`.
// `aligned_scratch_address` must be aligned to minAccelerationStructureScratchOffsetAlignment.
void record_blas_build_or_refit(VkCommandBuffer cmd,
                                const VkContext& ctx,
                                const RtBlasBuildDesc& desc,
                                const GpuAccelerationStructure& blas,
                                VkDeviceAddress aligned_scratch_address,
                                bool is_update) noexcept;

// Allocates or grows a TLAS backing buffer + VkAccelerationStructureKHR for up to `max_instances`.
[[nodiscard]] Status allocate_tlas(VkContext& ctx,
                                   uint32_t max_instances,
                                   GpuAccelerationStructure& out_tlas);

// Records a per-frame TLAS BUILD_KHR from a host-visible or device-local VkAccelerationStructureInstanceKHR buffer.
void record_tlas_build(VkCommandBuffer cmd,
                       const VkContext& ctx,
                       const GpuAccelerationStructure& tlas,
                       VkDeviceAddress instances_device_address,
                       uint32_t instance_count,
                       VkDeviceAddress aligned_scratch_address) noexcept;

void destroy_acceleration_structure(VkContext& ctx, GpuAccelerationStructure& as) noexcept;

// Builds an aligned Shader Binding Table (SBT) buffer from a created VK_KHR_ray_tracing_pipeline.
// Shader group indices are ordered contiguously: [0 .. raygen_count-1], [raygen .. +miss-1], [.. +hit-1], [.. +callable-1].
[[nodiscard]] Status create_sbt(VkContext& ctx,
                                VkPipeline rt_pipeline,
                                uint32_t raygen_count,
                                uint32_t miss_count,
                                uint32_t hit_count,
                                uint32_t callable_count,
                                GpuSbt& out_sbt);

void destroy_sbt(VkContext& ctx, GpuSbt& sbt) noexcept;

} // namespace stratum::rhi
