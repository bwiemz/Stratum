#include "stratum/rhi/vk_rt.hpp"
#include "stratum/core/memory.hpp"

#include <algorithm>
#include <cstring>
#include <vector>

namespace stratum::rhi {

namespace {

[[nodiscard]] VkAccelerationStructureGeometryKHR make_blas_geometry(const RtBlasBuildDesc& desc) noexcept {
    VkAccelerationStructureGeometryKHR geom{};
    geom.sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_KHR;
    geom.geometryType = VK_GEOMETRY_TYPE_TRIANGLES_KHR;
    geom.flags = desc.opaque
        ? static_cast<VkGeometryFlagsKHR>(VK_GEOMETRY_OPAQUE_BIT_KHR)
        : VkGeometryFlagsKHR{0u};
    geom.geometry.triangles.sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_TRIANGLES_DATA_KHR;
    geom.geometry.triangles.vertexFormat = desc.vertex_format;
    geom.geometry.triangles.vertexData.deviceAddress = desc.vertex_address;
    geom.geometry.triangles.vertexStride = desc.vertex_stride;
    geom.geometry.triangles.maxVertex = desc.max_vertex;
    geom.geometry.triangles.indexType = desc.index_type;
    geom.geometry.triangles.indexData.deviceAddress = desc.index_address;
    geom.geometry.triangles.transformData.deviceAddress = 0ULL;
    return geom;
}

[[nodiscard]] VkBuildAccelerationStructureFlagsKHR make_blas_build_flags(const RtBlasBuildDesc& desc) noexcept {
    VkBuildAccelerationStructureFlagsKHR flags = 0u;
    if (desc.allow_update) {
        flags |= VK_BUILD_ACCELERATION_STRUCTURE_ALLOW_UPDATE_BIT_KHR;
        flags |= VK_BUILD_ACCELERATION_STRUCTURE_PREFER_FAST_BUILD_BIT_KHR;
    } else {
        flags |= desc.prefer_fast_trace
            ? VK_BUILD_ACCELERATION_STRUCTURE_PREFER_FAST_TRACE_BIT_KHR
            : VK_BUILD_ACCELERATION_STRUCTURE_PREFER_FAST_BUILD_BIT_KHR;
        if (desc.allow_compaction) {
            flags |= VK_BUILD_ACCELERATION_STRUCTURE_ALLOW_COMPACTION_BIT_KHR;
        }
    }
    return flags;
}

[[nodiscard]] VkDeviceSize min_scratch_alignment(const VkContext& ctx) noexcept {
    const uint32_t prop = ctx.acceleration_structure_properties().minAccelerationStructureScratchOffsetAlignment;
    return std::max<VkDeviceSize>(prop, 256ULL);
}

[[nodiscard]] Status create_as_handle(VkContext& ctx,
                                      VkAccelerationStructureTypeKHR type,
                                      VkDeviceSize size,
                                      GpuAccelerationStructure& out_as) {
    const auto& vk = ctx.vk();
    VkDevice dev = ctx.device();

    auto buf_res = ctx.create_buffer_aligned(
        std::max<VkDeviceSize>(size, 256ULL),
        VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_STORAGE_BIT_KHR | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT,
        VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT,
        VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT,
        256ULL);
    if (!buf_res) {
        return std::unexpected(buf_res.error());
    }
    out_as.storage_buf = *buf_res;

    VkAccelerationStructureCreateInfoKHR asci{};
    asci.sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_CREATE_INFO_KHR;
    asci.buffer = out_as.storage_buf.buffer;
    asci.offset = 0ULL;
    asci.size = size;
    asci.type = type;
    if (vk.create_acceleration_structure_khr(dev, &asci, nullptr, &out_as.handle) != VK_SUCCESS) {
        ctx.destroy_buffer(out_as.storage_buf);
        out_as = GpuAccelerationStructure{};
        return std::unexpected(make_error(ErrorCode::VulkanError, "vkCreateAccelerationStructureKHR failed"));
    }

    VkAccelerationStructureDeviceAddressInfoKHR dai{};
    dai.sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_DEVICE_ADDRESS_INFO_KHR;
    dai.accelerationStructure = out_as.handle;
    out_as.device_address = vk.get_acceleration_structure_device_address_khr(dev, &dai);
    out_as.size = size;
    if (out_as.device_address == 0ULL) {
        destroy_acceleration_structure(ctx, out_as);
        return std::unexpected(make_error(ErrorCode::VulkanError, "vkGetAccelerationStructureDeviceAddressKHR returned 0"));
    }
    return {};
}

} // namespace

void destroy_acceleration_structure(VkContext& ctx, GpuAccelerationStructure& as) noexcept {
    if (ctx.is_initialized() && as.handle != VK_NULL_HANDLE && ctx.vk().destroy_acceleration_structure_khr) {
        ctx.vk().destroy_acceleration_structure_khr(ctx.device(), as.handle, nullptr);
    }
    if (ctx.is_initialized()) {
        ctx.destroy_buffer(as.storage_buf);
    }
    as = GpuAccelerationStructure{};
}

Status allocate_blas(VkContext& ctx,
                     const RtBlasBuildDesc& desc,
                     GpuAccelerationStructure& out_blas) {
    destroy_acceleration_structure(ctx, out_blas);
    if (!ctx.is_initialized() || !ctx.has_acceleration_structure()) {
        return std::unexpected(make_error(ErrorCode::Unsupported, "VK_KHR_acceleration_structure unavailable"));
    }
    if (desc.primitive_count == 0u || desc.vertex_address == 0ULL || desc.index_address == 0ULL) {
        return std::unexpected(make_error(ErrorCode::InvalidArgument, "Invalid BLAS build descriptor"));
    }

    const VkAccelerationStructureGeometryKHR geom = make_blas_geometry(desc);
    VkAccelerationStructureBuildGeometryInfoKHR bgi{};
    bgi.sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_GEOMETRY_INFO_KHR;
    bgi.type = VK_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL_KHR;
    bgi.flags = make_blas_build_flags(desc);
    bgi.mode = VK_BUILD_ACCELERATION_STRUCTURE_MODE_BUILD_KHR;
    bgi.geometryCount = 1u;
    bgi.pGeometries = &geom;

    VkAccelerationStructureBuildSizesInfoKHR sizes{};
    sizes.sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_SIZES_INFO_KHR;
    ctx.vk().get_acceleration_structure_build_sizes_khr(
        ctx.device(),
        VK_ACCELERATION_STRUCTURE_BUILD_TYPE_DEVICE_KHR,
        &bgi,
        &desc.primitive_count,
        &sizes);

    if (auto st = create_as_handle(ctx, VK_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL_KHR,
                                   sizes.accelerationStructureSize, out_blas); !st) {
        return st;
    }
    out_blas.build_scratch_size = sizes.buildScratchSize;
    out_blas.update_scratch_size = sizes.updateScratchSize;
    out_blas.max_primitives = desc.primitive_count;
    out_blas.allow_update = desc.allow_update;
    return {};
}

Status build_blas_immediate(VkContext& ctx,
                            const RtBlasBuildDesc& desc,
                            GpuAccelerationStructure& out_blas,
                            uint64_t* out_uncompacted_bytes) {
    destroy_acceleration_structure(ctx, out_blas);
    if (!ctx.is_initialized() || !ctx.has_acceleration_structure()) {
        return std::unexpected(make_error(ErrorCode::Unsupported, "VK_KHR_acceleration_structure unavailable"));
    }

    GpuAccelerationStructure uncompacted{};
    if (auto st = allocate_blas(ctx, desc, uncompacted); !st) {
        return st;
    }
    if (out_uncompacted_bytes) {
        *out_uncompacted_bytes = uncompacted.size;
    }

    const VkDeviceSize scratch_align = min_scratch_alignment(ctx);
    const VkDeviceSize scratch_alloc_size = std::max<VkDeviceSize>(uncompacted.build_scratch_size, 256ULL) + scratch_align;
    auto scratch_res = ctx.create_buffer_aligned(
        scratch_alloc_size,
        VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT,
        VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT,
        VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT,
        scratch_align);
    if (!scratch_res) {
        destroy_acceleration_structure(ctx, uncompacted);
        return std::unexpected(scratch_res.error());
    }
    GpuBuffer scratch_buf = *scratch_res;
    const VkDeviceAddress scratch_addr = stratum::align_up(scratch_buf.device_address, scratch_align);

    const bool do_compact = desc.allow_compaction && !desc.allow_update;
    VkQueryPool compact_qp = VK_NULL_HANDLE;
    if (do_compact) {
        VkQueryPoolCreateInfo qpci{};
        qpci.sType = VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO;
        qpci.queryType = VK_QUERY_TYPE_ACCELERATION_STRUCTURE_COMPACTED_SIZE_KHR;
        qpci.queryCount = 1u;
        if (ctx.vk().create_query_pool(ctx.device(), &qpci, nullptr, &compact_qp) != VK_SUCCESS) {
            ctx.destroy_buffer(scratch_buf);
            destroy_acceleration_structure(ctx, uncompacted);
            return std::unexpected(make_error(ErrorCode::VulkanError, "vkCreateQueryPool(COMPACTED_SIZE) failed"));
        }
    }

    Status build_st = ctx.immediate_submit([&](VkCommandBuffer cmd) {
        const auto& vk = ctx.vk();
        if (compact_qp != VK_NULL_HANDLE) {
            vk.cmd_reset_query_pool(cmd, compact_qp, 0u, 1u);
        }

        record_blas_build_or_refit(cmd, ctx, desc, uncompacted, scratch_addr, false);

        if (compact_qp != VK_NULL_HANDLE) {
            VkMemoryBarrier2 mb{};
            mb.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2;
            mb.srcStageMask = VK_PIPELINE_STAGE_2_ACCELERATION_STRUCTURE_BUILD_BIT_KHR;
            mb.srcAccessMask = VK_ACCESS_2_ACCELERATION_STRUCTURE_WRITE_BIT_KHR;
            mb.dstStageMask = VK_PIPELINE_STAGE_2_ACCELERATION_STRUCTURE_BUILD_BIT_KHR;
            mb.dstAccessMask = VK_ACCESS_2_ACCELERATION_STRUCTURE_READ_BIT_KHR;
            VkDependencyInfo dep{};
            dep.sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO;
            dep.memoryBarrierCount = 1u;
            dep.pMemoryBarriers = &mb;
            vk.cmd_pipeline_barrier2(cmd, &dep);

            vk.cmd_write_acceleration_structures_properties_khr(
                cmd, 1u, &uncompacted.handle,
                VK_QUERY_TYPE_ACCELERATION_STRUCTURE_COMPACTED_SIZE_KHR,
                compact_qp, 0u);
        }
    });

    ctx.destroy_buffer(scratch_buf);
    if (!build_st) {
        if (compact_qp != VK_NULL_HANDLE) {
            ctx.vk().destroy_query_pool(ctx.device(), compact_qp, nullptr);
        }
        destroy_acceleration_structure(ctx, uncompacted);
        return build_st;
    }

    if (do_compact && compact_qp != VK_NULL_HANDLE) {
        VkDeviceSize compacted_size = 0ULL;
        const VkResult qres = ctx.vk().get_query_pool_results(
            ctx.device(), compact_qp, 0u, 1u, sizeof(compacted_size), &compacted_size,
            sizeof(compacted_size), VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT);
        ctx.vk().destroy_query_pool(ctx.device(), compact_qp, nullptr);
        compact_qp = VK_NULL_HANDLE;

        if (qres == VK_SUCCESS && compacted_size > 0ULL && compacted_size < uncompacted.size) {
            GpuAccelerationStructure compacted{};
            if (auto cst = create_as_handle(ctx, VK_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL_KHR,
                                            compacted_size, compacted); cst) {
                compacted.max_primitives = uncompacted.max_primitives;
                compacted.allow_update = false;
                Status copy_st = ctx.immediate_submit([&](VkCommandBuffer cmd) {
                    VkCopyAccelerationStructureInfoKHR cinfo{};
                    cinfo.sType = VK_STRUCTURE_TYPE_COPY_ACCELERATION_STRUCTURE_INFO_KHR;
                    cinfo.src = uncompacted.handle;
                    cinfo.dst = compacted.handle;
                    cinfo.mode = VK_COPY_ACCELERATION_STRUCTURE_MODE_COMPACT_KHR;
                    ctx.vk().cmd_copy_acceleration_structure_khr(cmd, &cinfo);
                });
                if (copy_st) {
                    destroy_acceleration_structure(ctx, uncompacted);
                    out_blas = compacted;
                    return {};
                }
                destroy_acceleration_structure(ctx, compacted);
            }
        }
    }

    out_blas = uncompacted;
    return {};
}

void record_blas_build_or_refit(VkCommandBuffer cmd,
                                const VkContext& ctx,
                                const RtBlasBuildDesc& desc,
                                const GpuAccelerationStructure& blas,
                                VkDeviceAddress aligned_scratch_address,
                                bool is_update) noexcept {
    if (!ctx.has_acceleration_structure() || !blas.is_valid() || aligned_scratch_address == 0ULL) {
        return;
    }
    const VkAccelerationStructureGeometryKHR geom = make_blas_geometry(desc);
    VkAccelerationStructureBuildGeometryInfoKHR bgi{};
    bgi.sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_GEOMETRY_INFO_KHR;
    bgi.type = VK_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL_KHR;
    bgi.flags = make_blas_build_flags(desc);
    bgi.mode = (is_update && blas.allow_update)
        ? VK_BUILD_ACCELERATION_STRUCTURE_MODE_UPDATE_KHR
        : VK_BUILD_ACCELERATION_STRUCTURE_MODE_BUILD_KHR;
    bgi.srcAccelerationStructure = (bgi.mode == VK_BUILD_ACCELERATION_STRUCTURE_MODE_UPDATE_KHR)
        ? blas.handle : VK_NULL_HANDLE;
    bgi.dstAccelerationStructure = blas.handle;
    bgi.geometryCount = 1u;
    bgi.pGeometries = &geom;
    bgi.scratchData.deviceAddress = aligned_scratch_address;

    VkAccelerationStructureBuildRangeInfoKHR range{};
    range.primitiveCount = desc.primitive_count;
    range.primitiveOffset = desc.primitive_offset_bytes;
    range.firstVertex = desc.first_vertex;
    range.transformOffset = 0u;
    const VkAccelerationStructureBuildRangeInfoKHR* p_range = &range;

    ctx.vk().cmd_build_acceleration_structures_khr(cmd, 1u, &bgi, &p_range);
}

Status allocate_tlas(VkContext& ctx,
                     uint32_t max_instances,
                     GpuAccelerationStructure& out_tlas) {
    destroy_acceleration_structure(ctx, out_tlas);
    if (!ctx.is_initialized() || !ctx.has_acceleration_structure()) {
        return std::unexpected(make_error(ErrorCode::Unsupported, "VK_KHR_acceleration_structure unavailable"));
    }

    const uint32_t cap = std::max(max_instances, 1u);
    VkAccelerationStructureGeometryKHR geom{};
    geom.sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_KHR;
    geom.geometryType = VK_GEOMETRY_TYPE_INSTANCES_KHR;
    geom.geometry.instances.sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_INSTANCES_DATA_KHR;
    geom.geometry.instances.arrayOfPointers = VK_FALSE;

    VkAccelerationStructureBuildGeometryInfoKHR bgi{};
    bgi.sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_GEOMETRY_INFO_KHR;
    bgi.type = VK_ACCELERATION_STRUCTURE_TYPE_TOP_LEVEL_KHR;
    bgi.flags = VK_BUILD_ACCELERATION_STRUCTURE_PREFER_FAST_TRACE_BIT_KHR;
    bgi.mode = VK_BUILD_ACCELERATION_STRUCTURE_MODE_BUILD_KHR;
    bgi.geometryCount = 1u;
    bgi.pGeometries = &geom;

    VkAccelerationStructureBuildSizesInfoKHR sizes{};
    sizes.sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_SIZES_INFO_KHR;
    ctx.vk().get_acceleration_structure_build_sizes_khr(
        ctx.device(),
        VK_ACCELERATION_STRUCTURE_BUILD_TYPE_DEVICE_KHR,
        &bgi,
        &cap,
        &sizes);

    if (auto st = create_as_handle(ctx, VK_ACCELERATION_STRUCTURE_TYPE_TOP_LEVEL_KHR,
                                   sizes.accelerationStructureSize, out_tlas); !st) {
        return st;
    }
    out_tlas.build_scratch_size = sizes.buildScratchSize;
    out_tlas.update_scratch_size = sizes.updateScratchSize;
    out_tlas.max_primitives = cap;
    out_tlas.allow_update = false;
    return {};
}

void record_tlas_build(VkCommandBuffer cmd,
                       const VkContext& ctx,
                       const GpuAccelerationStructure& tlas,
                       VkDeviceAddress instances_device_address,
                       uint32_t instance_count,
                       VkDeviceAddress aligned_scratch_address) noexcept {
    if (!ctx.has_acceleration_structure() || !tlas.is_valid() || aligned_scratch_address == 0ULL) {
        return;
    }

    VkAccelerationStructureGeometryKHR geom{};
    geom.sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_KHR;
    geom.geometryType = VK_GEOMETRY_TYPE_INSTANCES_KHR;
    geom.flags = VK_GEOMETRY_OPAQUE_BIT_KHR;
    geom.geometry.instances.sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_INSTANCES_DATA_KHR;
    geom.geometry.instances.arrayOfPointers = VK_FALSE;
    geom.geometry.instances.data.deviceAddress = instances_device_address;

    VkAccelerationStructureBuildGeometryInfoKHR bgi{};
    bgi.sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_GEOMETRY_INFO_KHR;
    bgi.type = VK_ACCELERATION_STRUCTURE_TYPE_TOP_LEVEL_KHR;
    bgi.flags = VK_BUILD_ACCELERATION_STRUCTURE_PREFER_FAST_TRACE_BIT_KHR;
    bgi.mode = VK_BUILD_ACCELERATION_STRUCTURE_MODE_BUILD_KHR;
    bgi.dstAccelerationStructure = tlas.handle;
    bgi.geometryCount = 1u;
    bgi.pGeometries = &geom;
    bgi.scratchData.deviceAddress = aligned_scratch_address;

    VkAccelerationStructureBuildRangeInfoKHR range{};
    range.primitiveCount = std::min(instance_count, tlas.max_primitives);
    range.primitiveOffset = 0u;
    range.firstVertex = 0u;
    range.transformOffset = 0u;
    const VkAccelerationStructureBuildRangeInfoKHR* p_range = &range;

    ctx.vk().cmd_build_acceleration_structures_khr(cmd, 1u, &bgi, &p_range);
}

Status create_sbt(VkContext& ctx,
                  VkPipeline rt_pipeline,
                  uint32_t raygen_count,
                  uint32_t miss_count,
                  uint32_t hit_count,
                  uint32_t callable_count,
                  GpuSbt& out_sbt) {
    destroy_sbt(ctx, out_sbt);
    if (!ctx.is_initialized() || !ctx.has_ray_tracing_pipeline() || rt_pipeline == VK_NULL_HANDLE) {
        return std::unexpected(make_error(ErrorCode::InvalidArgument, "Invalid create_sbt arguments"));
    }

    const auto& rtp = ctx.ray_tracing_pipeline_properties();
    const render::SbtLayoutInfo layout = render::compute_sbt_layout(
        rtp.shaderGroupHandleSize,
        rtp.shaderGroupHandleAlignment,
        rtp.shaderGroupBaseAlignment,
        raygen_count,
        miss_count,
        hit_count,
        callable_count);
    if (!layout.valid) {
        return std::unexpected(make_error(ErrorCode::ValidationError, "Invalid SBT layout parameters"));
    }

    const uint32_t total_groups = raygen_count + miss_count + hit_count + callable_count;
    std::vector<uint8_t> handles(static_cast<size_t>(total_groups) * layout.handle_size);
    const VkResult hres = ctx.vk().get_ray_tracing_shader_group_handles_khr(
        ctx.device(), rt_pipeline, 0u, total_groups, handles.size(), handles.data());
    if (hres != VK_SUCCESS) {
        return std::unexpected(make_error(ErrorCode::VulkanError, "vkGetRayTracingShaderGroupHandlesKHR failed"));
    }

    const VkDeviceSize base_align = std::max<VkDeviceSize>(layout.base_alignment, 64ULL);
    auto buf_res = ctx.create_buffer_aligned(
        layout.total_bytes + base_align,
        VK_BUFFER_USAGE_SHADER_BINDING_TABLE_BIT_KHR | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT,
        VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
        VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
        base_align);
    if (!buf_res) {
        return std::unexpected(buf_res.error());
    }

    GpuBuffer sbt_buf = *buf_res;
    const VkDeviceAddress base_addr = stratum::align_up(sbt_buf.device_address, base_align);
    const VkDeviceSize addr_pad = base_addr - sbt_buf.device_address;
    uint8_t* dst = static_cast<uint8_t*>(sbt_buf.alloc.mapped) + addr_pad;
    std::memset(dst, 0, static_cast<size_t>(layout.total_bytes));

    uint32_t group_cursor = 0u;
    auto copy_region = [&](const render::SbtRegionLayout& reg, VkStridedDeviceAddressRegionKHR& out_reg) {
        if (reg.count == 0u || reg.size == 0ULL) {
            out_reg = VkStridedDeviceAddressRegionKHR{0ULL, 0ULL, 0ULL};
            return;
        }
        for (uint32_t i = 0u; i < reg.count; ++i) {
            std::memcpy(
                dst + reg.offset + static_cast<size_t>(i) * reg.stride,
                handles.data() + static_cast<size_t>(group_cursor) * layout.handle_size,
                layout.handle_size);
            ++group_cursor;
        }
        out_reg.deviceAddress = base_addr + reg.offset;
        out_reg.stride = reg.stride;
        out_reg.size = reg.size;
    };

    copy_region(layout.raygen, out_sbt.raygen_region);
    copy_region(layout.miss, out_sbt.miss_region);
    copy_region(layout.hit, out_sbt.hit_region);
    copy_region(layout.callable, out_sbt.callable_region);

    out_sbt.buffer = sbt_buf;
    out_sbt.layout = layout;
    return {};
}

void destroy_sbt(VkContext& ctx, GpuSbt& sbt) noexcept {
    if (ctx.is_initialized()) {
        ctx.destroy_buffer(sbt.buffer);
    }
    sbt = GpuSbt{};
}

} // namespace stratum::rhi
