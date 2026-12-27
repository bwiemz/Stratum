#include "stratum/rhi/metal_rhi_backend.hpp"

#include <format>

namespace stratum::rhi {

MtlPixelFormat to_mtl_pixel_format(RhiPixelFormat fmt) noexcept {
    switch (fmt) {
        case RhiPixelFormat::RGBA8_UNORM:       return MtlPixelFormat::RGBA8Unorm;
        case RhiPixelFormat::RGBA8_SRGB:        return MtlPixelFormat::RGBA8Unorm_sRGB;
        case RhiPixelFormat::BGRA8_UNORM:       return MtlPixelFormat::BGRA8Unorm;
        case RhiPixelFormat::RGBA16_FLOAT:      return MtlPixelFormat::RGBA16Float;
        case RhiPixelFormat::RG16_FLOAT:        return MtlPixelFormat::RG16Float;
        case RhiPixelFormat::RG16_UINT:         return MtlPixelFormat::RG16Uint;
        case RhiPixelFormat::R32_FLOAT:         return MtlPixelFormat::R32Float;
        case RhiPixelFormat::D32_FLOAT:         return MtlPixelFormat::Depth32Float;
        case RhiPixelFormat::D24_UNORM_S8_UINT: return MtlPixelFormat::Depth24Unorm_Stencil8;
        case RhiPixelFormat::BC1_UNORM:         return MtlPixelFormat::BC1_RGBA;
        case RhiPixelFormat::BC1_SRGB:          return MtlPixelFormat::BC1_RGBA_sRGB;
        case RhiPixelFormat::BC3_UNORM:         return MtlPixelFormat::BC3_RGBA;
        case RhiPixelFormat::BC3_SRGB:          return MtlPixelFormat::BC3_RGBA_sRGB;
        case RhiPixelFormat::BC5_UNORM:         return MtlPixelFormat::BC5_RGUnorm;
        case RhiPixelFormat::Unknown:           return MtlPixelFormat::Invalid;
    }
    return MtlPixelFormat::Invalid;
}

Result<MtlArgumentBindingPlan> build_mtl_argument_binding_plan(
    const SpirvReflection& refl,
    uint32_t vertex_buffer_index) {
    MtlArgumentBindingPlan plan{};
    plan.vertex_buffer_index = vertex_buffer_index;

    uint32_t next_buf = (refl.stage == ShaderStage::Vertex) ? (vertex_buffer_index + 1u) : 0u;
    uint32_t next_tex = 0u;
    uint32_t next_samp = 0u;

    if (refl.push_constants.has_value()) {
        plan.push_constant_buffer_index = next_buf++;
    }

    for (const SpirvResourceBinding& b : refl.bindings) {
        MtlBindingEntry entry{};
        entry.name = b.name;
        entry.vk_set = b.set;
        entry.vk_binding = b.binding;
        entry.kind = b.kind;

        if (b.kind == SpirvResourceKind::UniformBuffer || b.kind == SpirvResourceKind::StorageBuffer) {
            entry.mtl_index = next_buf++;
        } else if (b.kind == SpirvResourceKind::CombinedImageSampler) {
            entry.mtl_index = next_tex++;
            entry.mtl_sampler_index = next_samp++;
        } else if (b.kind == SpirvResourceKind::SampledImage || b.kind == SpirvResourceKind::StorageImage) {
            entry.mtl_index = next_tex++;
        } else if (b.kind == SpirvResourceKind::Sampler) {
            entry.mtl_index = next_samp++;
        } else {
            entry.mtl_index = next_buf++;
        }
        plan.entries.push_back(std::move(entry));
    }

    plan.buffer_count = next_buf;
    plan.texture_count = next_tex;
    plan.sampler_count = next_samp;
    plan.valid = (plan.buffer_count <= MtlArgumentBindingPlan::kMaxMetalBuffers) &&
                 (plan.texture_count <= MtlArgumentBindingPlan::kMaxMetalTextures) &&
                 (plan.sampler_count <= MtlArgumentBindingPlan::kMaxMetalSamplers);

    if (!plan.valid) {
        return std::unexpected(make_error(
            ErrorCode::ValidationError,
            std::format("Metal argument bindings exceed slot limits (buffers={}, textures={}, samplers={})",
                        plan.buffer_count, plan.texture_count, plan.sampler_count)));
    }
    return plan;
}

MtlRenderPipelinePlan build_stratum_pbr_mtl_pipeline_plan(bool alpha_blend) {
    MtlRenderPipelinePlan plan{};
    plan.vertex_stride_bytes = 24u;
    plan.vertex_attributes = {
        {0u, 0u, 0u, "MTLVertexFormatFloat3"},
        {1u, 0u, 12u, "MTLVertexFormatUInt"},
        {2u, 0u, 16u, "MTLVertexFormatUInt"},
        {3u, 0u, 20u, "MTLVertexFormatUInt"}
    };
    plan.color_format = MtlPixelFormat::RGBA16Float;
    plan.depth_format = MtlPixelFormat::Depth32Float;
    plan.depth_test = true;
    plan.depth_write = !alpha_blend;
    plan.alpha_blend = alpha_blend;
    plan.winding_ccw = true;
    plan.cull_back = !alpha_blend;
    return plan;
}

#if !(defined(__APPLE__) && defined(STRATUM_ENABLE_METAL))

MetalRhiBackend::~MetalRhiBackend() {
    shutdown();
}

Status MetalRhiBackend::init(const RhiDeviceConfig& config) {
    (void)config;
    caps_.backend = RhiBackendKind::Metal;
    caps_.device_name = "Apple Metal (Unavailable on this host OS)";
    caps_.api_version = "Metal 2.3 / 3.0";
    return std::unexpected(make_error(
        ErrorCode::Unsupported,
        "Metal backend requires macOS/iOS with -DSTRATUM_ENABLE_METAL=ON"));
}

void MetalRhiBackend::shutdown() noexcept {
    native_state_ = nullptr;
    initialized_ = false;
}

Status MetalRhiBackend::resize(uint32_t, uint32_t) {
    return std::unexpected(make_error(ErrorCode::Unsupported, "Metal backend is not active"));
}

Result<RhiFrameStats> MetalRhiBackend::render_world(const ecs::World&, const assets::AssetRegistry&) {
    return std::unexpected(make_error(ErrorCode::Unsupported, "Metal backend is not active"));
}

Status MetalRhiBackend::readback_rgba8(std::vector<uint8_t>&, uint32_t&, uint32_t&) {
    return std::unexpected(make_error(ErrorCode::Unsupported, "Metal backend is not active"));
}

Status MetalRhiBackend::dump_ppm(const std::filesystem::path&) {
    return std::unexpected(make_error(ErrorCode::Unsupported, "Metal backend is not active"));
}

RhiBackendInfo probe_metal_backend() {
    RhiBackendInfo info{};
    info.kind = RhiBackendKind::Metal;
    info.name = "metal";
    info.compiled_in = false;
    info.runtime_available = false;
    info.detail = "Metal backend available on macOS/iOS (-DSTRATUM_ENABLE_METAL=ON); pure-CPU translation helpers active";
    info.caps.backend = RhiBackendKind::Metal;
    info.caps.device_name = "Apple Metal (macOS/iOS target)";
    info.caps.api_version = "Metal 2.3 / 3.0";
    return info;
}

#endif

} // namespace stratum::rhi
