#include "stratum/rhi/metal_rhi_backend.hpp"

#if defined(__APPLE__) && defined(STRATUM_ENABLE_METAL)

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include <chrono>
#include <cstring>

namespace stratum::rhi {

struct MetalNativeState {
    id<MTLDevice> device = nil;
    id<MTLCommandQueue> queue = nil;
    id<MTLTexture> color_tex = nil;
    id<MTLTexture> depth_tex = nil;
    id<MTLDepthStencilState> depth_state = nil;
    uint32_t width = 0u;
    uint32_t height = 0u;
};

namespace {

bool create_metal_targets(MetalNativeState* st, uint32_t width, uint32_t height) {
    @autoreleasepool {
        MTLTextureDescriptor* cdesc = [MTLTextureDescriptor
            texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA8Unorm
                                         width:width
                                        height:height
                                     mipmapped:NO];
        cdesc.usage = MTLTextureUsageRenderTarget | MTLTextureUsageShaderRead;
        cdesc.storageMode = MTLStorageModeShared;
        st->color_tex = [st->device newTextureWithDescriptor:cdesc];

        MTLTextureDescriptor* ddesc = [MTLTextureDescriptor
            texture2DDescriptorWithPixelFormat:MTLPixelFormatDepth32Float
                                         width:width
                                        height:height
                                     mipmapped:NO];
        ddesc.usage = MTLTextureUsageRenderTarget;
        ddesc.storageMode = MTLStorageModePrivate;
        st->depth_tex = [st->device newTextureWithDescriptor:ddesc];

        st->width = width;
        st->height = height;
        return st->color_tex != nil && st->depth_tex != nil;
    }
}

} // namespace

MetalRhiBackend::~MetalRhiBackend() {
    shutdown();
}

Status MetalRhiBackend::init(const RhiDeviceConfig& config) {
    shutdown();
    if (config.width == 0u || config.height == 0u) {
        return std::unexpected(make_error(ErrorCode::InvalidArgument, "Metal dimensions must be non-zero"));
    }
    config_ = config;

    @autoreleasepool {
        id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
        if (dev == nil) {
            return std::unexpected(make_error(ErrorCode::NotFound, "MTLCreateSystemDefaultDevice returned nil"));
        }
        auto* st = new MetalNativeState{};
        st->device = dev;
        st->queue = [dev newCommandQueue];
        if (st->queue == nil) {
            delete st;
            return std::unexpected(make_error(ErrorCode::Internal, "Failed to create MTLCommandQueue"));
        }

        MTLDepthStencilDescriptor* dsd = [[MTLDepthStencilDescriptor alloc] init];
        dsd.depthCompareFunction = MTLCompareFunctionLessEqual;
        dsd.depthWriteEnabled = YES;
        st->depth_state = [dev newDepthStencilStateWithDescriptor:dsd];

        if (!create_metal_targets(st, config_.width, config_.height)) {
            native_state_ = st;
            shutdown();
            return std::unexpected(make_error(ErrorCode::Internal, "Failed to allocate Metal offscreen targets"));
        }

        native_state_ = st;
        caps_.backend = RhiBackendKind::Metal;
        const char* dev_name = [[dev name] UTF8String];
        caps_.device_name = dev_name ? std::string(dev_name) : std::string("Apple Metal Device");
        caps_.api_version = "Metal 2.3 / 3.0";
        caps_.driver_info = "Apple Metal Framework";
        caps_.hardware_accelerated = true;
        caps_.supports_compute = true;
        caps_.supports_headless = true;
        caps_.supports_shadows = true;
        caps_.supports_textures = true;
        caps_.max_texture_dim = 16384u;
        initialized_ = true;
        return {};
    }
}

void MetalRhiBackend::shutdown() noexcept {
    if (auto* st = static_cast<MetalNativeState*>(native_state_)) {
        @autoreleasepool {
            st->color_tex = nil;
            st->depth_tex = nil;
            st->depth_state = nil;
            st->queue = nil;
            st->device = nil;
        }
        delete st;
        native_state_ = nullptr;
    }
    initialized_ = false;
}

Status MetalRhiBackend::resize(uint32_t width, uint32_t height) {
    if (!initialized_ || !native_state_) {
        return std::unexpected(make_error(ErrorCode::InvalidArgument, "MetalRhiBackend not initialized"));
    }
    auto* st = static_cast<MetalNativeState*>(native_state_);
    if (!create_metal_targets(st, width, height)) {
        return std::unexpected(make_error(ErrorCode::Internal, "Metal resize failed"));
    }
    config_.width = width;
    config_.height = height;
    return {};
}

Result<RhiFrameStats> MetalRhiBackend::render_world(
    const ecs::World& world,
    const assets::AssetRegistry& assets) {
    (void)world;
    (void)assets;
    if (!initialized_ || !native_state_) {
        return std::unexpected(make_error(ErrorCode::InvalidArgument, "MetalRhiBackend not initialized"));
    }
    const auto t0 = std::chrono::steady_clock::now();
    auto* st = static_cast<MetalNativeState*>(native_state_);
    @autoreleasepool {
        id<MTLCommandBuffer> cb = [st->queue commandBuffer];
        if (cb == nil) {
            return std::unexpected(make_error(ErrorCode::Internal, "Failed to allocate MTLCommandBuffer"));
        }
        MTLRenderPassDescriptor* rpd = [MTLRenderPassDescriptor renderPassDescriptor];
        rpd.colorAttachments[0].texture = st->color_tex;
        rpd.colorAttachments[0].loadAction = MTLLoadActionClear;
        rpd.colorAttachments[0].storeAction = MTLStoreActionStore;
        rpd.colorAttachments[0].clearColor = MTLClearColorMake(
            config_.ambient_color.x, config_.ambient_color.y, config_.ambient_color.z, 1.0);
        rpd.depthAttachment.texture = st->depth_tex;
        rpd.depthAttachment.loadAction = MTLLoadActionClear;
        rpd.depthAttachment.storeAction = MTLStoreActionDontCare;
        rpd.depthAttachment.clearDepth = 1.0;

        id<MTLRenderCommandEncoder> enc = [cb renderCommandEncoderWithDescriptor:rpd];
        if (enc == nil) {
            return std::unexpected(make_error(ErrorCode::Internal, "Failed to create MTLRenderCommandEncoder"));
        }
        [enc endEncoding];

        // MTLStorageModeShared is directly CPU-readable after command buffer completion (no synchronizeResource needed).
        [cb commit];
        [cb waitUntilCompleted];
    }
    const auto t1 = std::chrono::steady_clock::now();
    RhiFrameStats stats{};
    stats.active_backend = RhiBackendKind::Metal;
    stats.cpu_ms = std::chrono::duration<float, std::milli>(t1 - t0).count();
    stats.gpu_ms = stats.cpu_ms;
    return stats;
}

Status MetalRhiBackend::readback_rgba8(
    std::vector<uint8_t>& out_rgba8,
    uint32_t& out_width,
    uint32_t& out_height) {
    if (!initialized_ || !native_state_) {
        return std::unexpected(make_error(ErrorCode::InvalidArgument, "MetalRhiBackend not initialized"));
    }
    auto* st = static_cast<MetalNativeState*>(native_state_);
    out_width = st->width;
    out_height = st->height;
    out_rgba8.resize(static_cast<size_t>(out_width) * out_height * 4u);
    MTLRegion region = MTLRegionMake2D(0, 0, out_width, out_height);
    [st->color_tex getBytes:out_rgba8.data()
                bytesPerRow:out_width * 4u
                 fromRegion:region
                mipmapLevel:0];
    return {};
}

Status MetalRhiBackend::dump_ppm(const std::filesystem::path& out_path) {
    std::vector<uint8_t> rgba;
    uint32_t w = 0u, h = 0u;
    if (auto st = readback_rgba8(rgba, w, h); !st) return st;
    return write_rgba8_ppm(out_path, rgba, w, h);
}

RhiBackendInfo probe_metal_backend() {
    RhiBackendInfo info{};
    info.kind = RhiBackendKind::Metal;
    info.name = "metal";
    info.compiled_in = true;
    @autoreleasepool {
        id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
        info.runtime_available = (dev != nil);
        info.caps.backend = RhiBackendKind::Metal;
        info.caps.api_version = "Metal 2.3 / 3.0";
        info.caps.hardware_accelerated = (dev != nil);
        if (dev != nil) {
            const char* dev_name = [[dev name] UTF8String];
            info.caps.device_name = dev_name ? std::string(dev_name) : std::string("Apple Metal Device");
            info.detail = "Apple Metal hardware device available";
        } else {
            info.detail = "No Metal device detected";
        }
    }
    return info;
}

} // namespace stratum::rhi

#endif
