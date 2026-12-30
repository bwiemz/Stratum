#include "stratum/rhi/metal_rhi_backend.hpp"
#include "stratum/rhi/backend_plan.hpp"

#if defined(__APPLE__) && defined(STRATUM_ENABLE_METAL)

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include "stratum/assets/mesh.hpp"
#include "stratum/assets/texture_compress.hpp"
#include "stratum/core/hash.hpp"
#include "stratum/ecs/components.hpp"
#include "stratum/terrain/terrain_data.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <unordered_map>
#include <vector>

namespace stratum::rhi {

namespace {

struct alignas(16) MtlSceneUniforms {
    float view_proj[16]{};
    float inv_view_proj[16]{};
    float light_vp[16]{};
    float cam_pos_exposure[4]{};
    float sun_dir_int[4]{};
    float sun_color_bias[4]{};
    float ambient_shadow[4]{};
    float fog_color_density[4]{};
    float fog_params[4]{};
    float sky_zenith[4]{};
    float sky_horizon[4]{};
};

struct alignas(16) MtlDrawUniforms {
    float model[16]{};
    float normal_mat[16]{};
    float base_color[4]{};
    float pbr_params[4]{};
    float emissive_color[4]{};
    uint32_t tex_flags[4]{};
};

struct MtlTerrainVert {
    float pos[3];
    float normal[3];
    float albedo[3];
    float rm[2];
};

struct MtlMeshCacheEntry {
    id<MTLBuffer> vb = nil;
    id<MTLBuffer> ib = nil;
    uint32_t index_count = 0u;
};

struct MtlTerrainCacheEntry {
    uint64_t revision = 0u;
    MtlMeshCacheEntry mesh{};
};

void store_mtl_mat4(const Mat4& m, float out[16]) noexcept {
    std::memcpy(out, &m.cols[0].x, sizeof(float) * 16u);
}

void store_mtl_normal_mat4(const Mat4& wm, float out[16]) noexcept {
    std::memset(out, 0, sizeof(float) * 16u);
    const float a00 = wm.cols[0].x, a01 = wm.cols[1].x, a02 = wm.cols[2].x;
    const float a10 = wm.cols[0].y, a11 = wm.cols[1].y, a12 = wm.cols[2].y;
    const float a20 = wm.cols[0].z, a21 = wm.cols[1].z, a22 = wm.cols[2].z;
    const float c00 = a11 * a22 - a12 * a21;
    const float c01 = a12 * a20 - a10 * a22;
    const float c02 = a10 * a21 - a11 * a20;
    const float c10 = a02 * a21 - a01 * a22;
    const float c11 = a00 * a22 - a02 * a20;
    const float c12 = a01 * a20 - a00 * a21;
    const float c20 = a01 * a12 - a02 * a11;
    const float c21 = a02 * a10 - a00 * a12;
    const float c22 = a00 * a11 - a01 * a10;
    const float det = a00 * c00 + a01 * c01 + a02 * c02;
    const float s = (det < 0.0f) ? -1.0f : 1.0f;
    out[0] = c00 * s; out[1] = c10 * s; out[2] = c20 * s;
    out[4] = c01 * s; out[5] = c11 * s; out[6] = c21 * s;
    out[8] = c02 * s; out[9] = c12 * s; out[10] = c22 * s;
    out[15] = 1.0f;
}

} // namespace

struct MetalNativeState {
    id<MTLDevice> device = nil;
    id<MTLCommandQueue> queue = nil;
    id<MTLLibrary> library = nil;

    id<MTLRenderPipelineState> shadow_pso = nil;
    id<MTLRenderPipelineState> sky_pso = nil;
    id<MTLRenderPipelineState> pbr_opaque_pso = nil;
    id<MTLRenderPipelineState> pbr_blend_pso = nil;
    id<MTLRenderPipelineState> terrain_pso = nil;
    id<MTLRenderPipelineState> tonemap_pso = nil;
    id<MTLRenderPipelineState> ui_pso = nil;

    id<MTLDepthStencilState> depth_write_state = nil;
    id<MTLDepthStencilState> depth_readonly_state = nil;
    id<MTLDepthStencilState> depth_disabled_state = nil;

    id<MTLSamplerState> linear_sampler = nil;
    id<MTLSamplerState> point_sampler = nil;

    id<MTLTexture> shadow_tex = nil;
    id<MTLTexture> hdr_tex = nil;
    id<MTLTexture> depth_tex = nil;
    id<MTLTexture> ldr_tex = nil;

    id<MTLTexture> default_white_tex = nil;
    id<MTLTexture> default_normal_tex = nil;
    id<MTLTexture> default_orm_tex = nil;
    id<MTLTexture> default_black_tex = nil;
    id<MTLTexture> ui_font_tex = nil;
    uint64_t ui_font_hash = 0ULL;
    uint32_t ui_font_w = 0u;
    uint32_t ui_font_h = 0u;

    std::unordered_map<uint64_t, MtlMeshCacheEntry> meshes;
    std::unordered_map<uint64_t, MtlTerrainCacheEntry> terrains;
    std::unordered_map<uint64_t, id<MTLTexture>> textures;

    const RhiUiOverlayData* ui_overlay = nullptr;
    uint32_t width = 0u;
    uint32_t height = 0u;
    uint32_t shadow_size = 1024u;
};

namespace {

MTLStorageMode mtl_cpu_accessible_tex_storage_mode(id<MTLDevice> dev) noexcept {
#if TARGET_OS_IPHONE
    (void)dev;
    return MTLStorageModeShared;
#else
    if ([dev respondsToSelector:@selector(hasUnifiedMemory)] && [dev hasUnifiedMemory]) {
        return MTLStorageModeShared;
    }
    return MTLStorageModeManaged;
#endif
}

id<MTLTexture> make_1x1_mtl_tex(id<MTLDevice> dev, const uint8_t rgba[4]) {
    MTLTextureDescriptor* td = [MTLTextureDescriptor
        texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA8Unorm width:1 height:1 mipmapped:NO];
    td.usage = MTLTextureUsageShaderRead;
    td.storageMode = mtl_cpu_accessible_tex_storage_mode(dev);
    id<MTLTexture> tex = [dev newTextureWithDescriptor:td];
    if (tex != nil) {
        [tex replaceRegion:MTLRegionMake2D(0, 0, 1, 1) mipmapLevel:0 withBytes:rgba bytesPerRow:4];
    }
    return tex;
}

bool create_metal_targets(MetalNativeState* st, uint32_t width, uint32_t height, uint32_t shadow_size) {
    @autoreleasepool {
        st->shadow_size = std::clamp(shadow_size, 256u, 2048u);

        MTLTextureDescriptor* sdesc = [MTLTextureDescriptor
            texture2DDescriptorWithPixelFormat:MTLPixelFormatDepth32Float
                                         width:st->shadow_size
                                        height:st->shadow_size
                                     mipmapped:NO];
        sdesc.usage = MTLTextureUsageRenderTarget | MTLTextureUsageShaderRead;
        sdesc.storageMode = MTLStorageModePrivate;
        st->shadow_tex = [st->device newTextureWithDescriptor:sdesc];

        MTLTextureDescriptor* hdesc = [MTLTextureDescriptor
            texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA16Float
                                         width:width
                                        height:height
                                     mipmapped:NO];
        hdesc.usage = MTLTextureUsageRenderTarget | MTLTextureUsageShaderRead;
        hdesc.storageMode = MTLStorageModePrivate;
        st->hdr_tex = [st->device newTextureWithDescriptor:hdesc];

        MTLTextureDescriptor* ddesc = [MTLTextureDescriptor
            texture2DDescriptorWithPixelFormat:MTLPixelFormatDepth32Float
                                         width:width
                                        height:height
                                     mipmapped:NO];
        ddesc.usage = MTLTextureUsageRenderTarget;
        ddesc.storageMode = MTLStorageModePrivate;
        st->depth_tex = [st->device newTextureWithDescriptor:ddesc];

        MTLTextureDescriptor* ldesc = [MTLTextureDescriptor
            texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA8Unorm
                                         width:width
                                        height:height
                                     mipmapped:NO];
        ldesc.usage = MTLTextureUsageRenderTarget | MTLTextureUsageShaderRead;
        ldesc.storageMode = mtl_cpu_accessible_tex_storage_mode(st->device);
        st->ldr_tex = [st->device newTextureWithDescriptor:ldesc];

        st->width = width;
        st->height = height;
        return st->shadow_tex != nil && st->hdr_tex != nil && st->depth_tex != nil && st->ldr_tex != nil;
    }
}

Status create_metal_pipelines(MetalNativeState* st) {
    @autoreleasepool {
        const auto& msl = metal_embedded_msl_shaders();
        NSString* src = [[NSString alloc] initWithBytes:msl.combined_library.data()
                                                 length:msl.combined_library.size()
                                               encoding:NSUTF8StringEncoding];
        NSError* err = nil;
        MTLCompileOptions* opts = [[MTLCompileOptions alloc] init];
        st->library = [st->device newLibraryWithSource:src options:opts error:&err];
        if (st->library == nil) {
            const char* emsg = err ? [[err localizedDescription] UTF8String] : "unknown MSL compile error";
            return std::unexpected(make_error(ErrorCode::ValidationError, std::string("Metal MSL compile failed: ") + (emsg ? emsg : "")));
        }

        auto make_packed_vd = []() {
            MTLVertexDescriptor* vd = [[MTLVertexDescriptor alloc] init];
            vd.attributes[0].format = MTLVertexFormatFloat3; vd.attributes[0].offset = 0;  vd.attributes[0].bufferIndex = 0;
            vd.attributes[1].format = MTLVertexFormatUInt;   vd.attributes[1].offset = 12; vd.attributes[1].bufferIndex = 0;
            vd.attributes[2].format = MTLVertexFormatUInt;   vd.attributes[2].offset = 16; vd.attributes[2].bufferIndex = 0;
            vd.attributes[3].format = MTLVertexFormatUInt;   vd.attributes[3].offset = 20; vd.attributes[3].bufferIndex = 0;
            vd.layouts[0].stride = sizeof(assets::PackedVertex);
            return vd;
        };

        auto build_pso = [&](NSString* vs_name, NSString* fs_name, MTLVertexDescriptor* vd,
                             MTLPixelFormat color_fmt, MTLPixelFormat depth_fmt, bool alpha_blend,
                             id<MTLRenderPipelineState>& out_pso) -> Status {
            MTLRenderPipelineDescriptor* pd = [[MTLRenderPipelineDescriptor alloc] init];
            pd.vertexFunction = [st->library newFunctionWithName:vs_name];
            if (fs_name != nil) {
                pd.fragmentFunction = [st->library newFunctionWithName:fs_name];
            }
            if (vd != nil) pd.vertexDescriptor = vd;
            if (color_fmt != MTLPixelFormatInvalid) {
                pd.colorAttachments[0].pixelFormat = color_fmt;
                if (alpha_blend) {
                    pd.colorAttachments[0].blendingEnabled = YES;
                    pd.colorAttachments[0].sourceRGBBlendFactor = MTLBlendFactorSourceAlpha;
                    pd.colorAttachments[0].destinationRGBBlendFactor = MTLBlendFactorOneMinusSourceAlpha;
                    pd.colorAttachments[0].rgbBlendOperation = MTLBlendOperationAdd;
                    pd.colorAttachments[0].sourceAlphaBlendFactor = MTLBlendFactorOne;
                    pd.colorAttachments[0].destinationAlphaBlendFactor = MTLBlendFactorOneMinusSourceAlpha;
                    pd.colorAttachments[0].alphaBlendOperation = MTLBlendOperationAdd;
                }
            }
            pd.depthAttachmentPixelFormat = depth_fmt;
            NSError* perr = nil;
            out_pso = [st->device newRenderPipelineStateWithDescriptor:pd error:&perr];
            if (out_pso == nil) {
                const char* em = perr ? [[perr localizedDescription] UTF8String] : "pipeline build failed";
                return std::unexpected(make_error(ErrorCode::Internal, std::string("Metal PSO failed: ") + (em ? em : "")));
            }
            return {};
        };

        MTLVertexDescriptor* packed_vd = make_packed_vd();
        if (auto r = build_pso(@"shadow_vs", nil, packed_vd, MTLPixelFormatInvalid, MTLPixelFormatDepth32Float, false, st->shadow_pso); !r) return r;
        if (auto r = build_pso(@"sky_vs", @"sky_fs", nil, MTLPixelFormatRGBA16Float, MTLPixelFormatDepth32Float, false, st->sky_pso); !r) return r;
        if (auto r = build_pso(@"pbr_vs", @"pbr_fs", packed_vd, MTLPixelFormatRGBA16Float, MTLPixelFormatDepth32Float, false, st->pbr_opaque_pso); !r) return r;
        if (auto r = build_pso(@"pbr_vs", @"pbr_fs", packed_vd, MTLPixelFormatRGBA16Float, MTLPixelFormatDepth32Float, true, st->pbr_blend_pso); !r) return r;

        MTLVertexDescriptor* terr_vd = [[MTLVertexDescriptor alloc] init];
        terr_vd.attributes[0].format = MTLVertexFormatFloat3; terr_vd.attributes[0].offset = 0;  terr_vd.attributes[0].bufferIndex = 0;
        terr_vd.attributes[1].format = MTLVertexFormatFloat3; terr_vd.attributes[1].offset = 12; terr_vd.attributes[1].bufferIndex = 0;
        terr_vd.attributes[2].format = MTLVertexFormatFloat3; terr_vd.attributes[2].offset = 24; terr_vd.attributes[2].bufferIndex = 0;
        terr_vd.attributes[3].format = MTLVertexFormatFloat2; terr_vd.attributes[3].offset = 36; terr_vd.attributes[3].bufferIndex = 0;
        terr_vd.layouts[0].stride = sizeof(MtlTerrainVert);
        if (auto r = build_pso(@"terrain_vs", @"terrain_fs", terr_vd, MTLPixelFormatRGBA16Float, MTLPixelFormatDepth32Float, false, st->terrain_pso); !r) return r;

        if (auto r = build_pso(@"tonemap_vs", @"tonemap_fs", nil, MTLPixelFormatRGBA8Unorm, MTLPixelFormatInvalid, false, st->tonemap_pso); !r) return r;

        MTLVertexDescriptor* ui_vd = [[MTLVertexDescriptor alloc] init];
        ui_vd.attributes[0].format = MTLVertexFormatFloat2; ui_vd.attributes[0].offset = 0;  ui_vd.attributes[0].bufferIndex = 0;
        ui_vd.attributes[1].format = MTLVertexFormatFloat2; ui_vd.attributes[1].offset = 8;  ui_vd.attributes[1].bufferIndex = 0;
        ui_vd.attributes[2].format = MTLVertexFormatUInt;   ui_vd.attributes[2].offset = 16; ui_vd.attributes[2].bufferIndex = 0;
        ui_vd.attributes[3].format = MTLVertexFormatUInt;   ui_vd.attributes[3].offset = 20; ui_vd.attributes[3].bufferIndex = 0;
        ui_vd.layouts[0].stride = sizeof(RhiUiVertex);
        if (auto r = build_pso(@"ui_vs", @"ui_fs", ui_vd, MTLPixelFormatRGBA8Unorm, MTLPixelFormatInvalid, true, st->ui_pso); !r) return r;

        return {};
    }
}

const MtlMeshCacheEntry* ensure_metal_mesh(MetalNativeState* st, uint64_t mesh_id, const assets::AssetRegistry& assets) {
    if (auto it = st->meshes.find(mesh_id); it != st->meshes.end()) return &it->second;
    const assets::MeshData* md = assets.get_mesh(mesh_id);
    if (!md || md->vertices.empty() || md->indices.empty()) return nullptr;
    MtlMeshCacheEntry e{};
    e.vb = [st->device newBufferWithBytes:md->vertices.data()
                                   length:md->vertices.size() * sizeof(assets::PackedVertex)
                                  options:MTLResourceStorageModeShared];
    e.ib = [st->device newBufferWithBytes:md->indices.data()
                                   length:md->indices.size() * sizeof(uint32_t)
                                  options:MTLResourceStorageModeShared];
    e.index_count = static_cast<uint32_t>(md->indices.size());
    if (e.vb == nil || e.ib == nil) return nullptr;
    auto [ins, ok] = st->meshes.emplace(mesh_id, std::move(e));
    (void)ok;
    return &ins->second;
}

id<MTLTexture> ensure_metal_texture(MetalNativeState* st, uint64_t tex_id,
                                    const assets::AssetRegistry& assets, bool force_linear,
                                    id<MTLTexture> fallback) {
    if (tex_id == 0u) return fallback;
    const uint64_t key = tex_id ^ (force_linear ? 0x9E3779B97F4A7C15ULL : 0ULL);
    if (auto it = st->textures.find(key); it != st->textures.end()) return it->second;
    const assets::TextureData* td = assets.get_texture(tex_id);
    if (!td || td->width == 0u || td->height == 0u || !td->has_pixel_payload()) return fallback;
    std::vector<uint8_t> decoded;
    const uint8_t* pixels = nullptr;
    if (!td->rgba8.empty()) {
        pixels = td->rgba8.data();
    } else if (td->is_block_compressed()) {
        auto dec = assets::decompress_texture_to_rgba8(*td, false);
        if (!dec || dec->rgba8.empty()) return fallback;
        decoded = std::move(dec->rgba8);
        pixels = decoded.data();
    } else {
        return fallback;
    }
    const MTLPixelFormat fmt = (!force_linear && td->srgb) ? MTLPixelFormatRGBA8Unorm_sRGB : MTLPixelFormatRGBA8Unorm;
    MTLTextureDescriptor* desc = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:fmt
                                                                                    width:td->width
                                                                                   height:td->height
                                                                                mipmapped:NO];
    desc.usage = MTLTextureUsageShaderRead;
    desc.storageMode = mtl_cpu_accessible_tex_storage_mode(st->device);
    id<MTLTexture> tex = [st->device newTextureWithDescriptor:desc];
    if (tex == nil) return fallback;
    [tex replaceRegion:MTLRegionMake2D(0, 0, td->width, td->height)
           mipmapLevel:0
             withBytes:pixels
           bytesPerRow:td->width * 4u];
    st->textures.emplace(key, tex);
    return tex;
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
        st->depth_write_state = [dev newDepthStencilStateWithDescriptor:dsd];
        dsd.depthWriteEnabled = NO;
        st->depth_readonly_state = [dev newDepthStencilStateWithDescriptor:dsd];
        dsd.depthCompareFunction = MTLCompareFunctionAlways;
        st->depth_disabled_state = [dev newDepthStencilStateWithDescriptor:dsd];

        MTLSamplerDescriptor* lsd = [[MTLSamplerDescriptor alloc] init];
        lsd.minFilter = MTLSamplerMinMagFilterLinear;
        lsd.magFilter = MTLSamplerMinMagFilterLinear;
        lsd.sAddressMode = MTLSamplerAddressModeRepeat;
        lsd.tAddressMode = MTLSamplerAddressModeRepeat;
        st->linear_sampler = [dev newSamplerStateWithDescriptor:lsd];

        MTLSamplerDescriptor* psd = [[MTLSamplerDescriptor alloc] init];
        psd.minFilter = MTLSamplerMinMagFilterNearest;
        psd.magFilter = MTLSamplerMinMagFilterNearest;
        psd.sAddressMode = MTLSamplerAddressModeClampToEdge;
        psd.tAddressMode = MTLSamplerAddressModeClampToEdge;
        st->point_sampler = [dev newSamplerStateWithDescriptor:psd];

        const uint8_t white[4] = {255u, 255u, 255u, 255u};
        const uint8_t flat_n[4] = {128u, 128u, 255u, 255u};
        const uint8_t def_orm[4] = {255u, 255u, 0u, 255u};
        const uint8_t black[4] = {0u, 0u, 0u, 255u};
        st->default_white_tex = make_1x1_mtl_tex(dev, white);
        st->default_normal_tex = make_1x1_mtl_tex(dev, flat_n);
        st->default_orm_tex = make_1x1_mtl_tex(dev, def_orm);
        st->default_black_tex = make_1x1_mtl_tex(dev, black);

        native_state_ = st;
        if (auto pst = create_metal_pipelines(st); !pst) {
            shutdown();
            return pst;
        }
        if (!create_metal_targets(st, config_.width, config_.height, config_.shadow_map_size)) {
            shutdown();
            return std::unexpected(make_error(ErrorCode::Internal, "Failed to allocate Metal offscreen targets"));
        }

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
            st->meshes.clear();
            st->terrains.clear();
            st->textures.clear();
            st->shadow_tex = nil;
            st->hdr_tex = nil;
            st->depth_tex = nil;
            st->ldr_tex = nil;
            st->default_white_tex = nil;
            st->default_normal_tex = nil;
            st->default_orm_tex = nil;
            st->default_black_tex = nil;
            st->ui_font_tex = nil;
            st->shadow_pso = nil;
            st->sky_pso = nil;
            st->pbr_opaque_pso = nil;
            st->pbr_blend_pso = nil;
            st->terrain_pso = nil;
            st->tonemap_pso = nil;
            st->ui_pso = nil;
            st->depth_write_state = nil;
            st->depth_readonly_state = nil;
            st->depth_disabled_state = nil;
            st->linear_sampler = nil;
            st->point_sampler = nil;
            st->library = nil;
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
    if (width == 0u || height == 0u) {
        return std::unexpected(make_error(ErrorCode::InvalidArgument, "Invalid Metal resize dimensions"));
    }
    auto* st = static_cast<MetalNativeState*>(native_state_);
    if (!create_metal_targets(st, width, height, st->shadow_size)) {
        return std::unexpected(make_error(ErrorCode::Internal, "Metal resize failed"));
    }
    config_.width = width;
    config_.height = height;
    return {};
}

Result<RhiFrameStats> MetalRhiBackend::render_world(
    const ecs::World& world,
    const assets::AssetRegistry& assets) {
    if (!initialized_ || !native_state_) {
        return std::unexpected(make_error(ErrorCode::InvalidArgument, "MetalRhiBackend not initialized"));
    }
    const auto t0 = std::chrono::steady_clock::now();
    auto* st = static_cast<MetalNativeState*>(native_state_);

    const RhiSceneCameraAndLights sc = extract_rhi_scene_camera_and_lights(world, config_.ambient_color);
    const float aspect = static_cast<float>(st->width) / static_cast<float>(st->height);
    const Mat4 view = Mat4::look_at(sc.cam_pos, sc.cam_pos + sc.cam_fwd, sc.cam_up);
    Mat4 proj = Mat4::perspective_vk(radians(sc.fov_deg), aspect, sc.near_z, sc.far_z);
    proj.cols[1].y = -proj.cols[1].y;
    const Mat4 view_proj = proj * view;
    const Mat4 inv_vp = view_proj.inverse();

    const Vec3 sun_l = normalize(-sc.sun_dir);
    const Vec3 sun_up = (std::abs(sun_l.y) > 0.95f) ? Vec3(0.0f, 0.0f, 1.0f) : Vec3(0.0f, 1.0f, 0.0f);
    const float ext = std::min(config_.shadow_ortho_half_extent, 32.0f);
    const Vec3 focus(0.0f, 0.0f, 0.0f);
    const Mat4 light_view = Mat4::look_at(focus + sun_l * (ext * 1.4f), focus, sun_up);
    Mat4 light_proj = Mat4::ortho_vk(-ext, ext, -ext, ext, 0.5f, ext * 3.2f);
    light_proj.cols[1].y = -light_proj.cols[1].y;
    const Mat4 light_vp = light_proj * light_view;

    MtlSceneUniforms scene_u{};
    store_mtl_mat4(view_proj, scene_u.view_proj);
    store_mtl_mat4(inv_vp, scene_u.inv_view_proj);
    store_mtl_mat4(light_vp, scene_u.light_vp);
    scene_u.cam_pos_exposure[0] = sc.cam_pos.x; scene_u.cam_pos_exposure[1] = sc.cam_pos.y;
    scene_u.cam_pos_exposure[2] = sc.cam_pos.z; scene_u.cam_pos_exposure[3] = config_.exposure;
    scene_u.sun_dir_int[0] = sc.sun_dir.x; scene_u.sun_dir_int[1] = sc.sun_dir.y;
    scene_u.sun_dir_int[2] = sc.sun_dir.z; scene_u.sun_dir_int[3] = sc.sun_intensity;
    scene_u.sun_color_bias[0] = sc.sun_color.x; scene_u.sun_color_bias[1] = sc.sun_color.y;
    scene_u.sun_color_bias[2] = sc.sun_color.z; scene_u.sun_color_bias[3] = config_.shadow_bias;
    scene_u.ambient_shadow[0] = sc.ambient_color.x; scene_u.ambient_shadow[1] = sc.ambient_color.y;
    scene_u.ambient_shadow[2] = sc.ambient_color.z; scene_u.ambient_shadow[3] = sc.sun_cast_shadows ? 1.0f : 0.0f;
    scene_u.fog_color_density[0] = sc.fog_color.x; scene_u.fog_color_density[1] = sc.fog_color.y;
    scene_u.fog_color_density[2] = sc.fog_color.z; scene_u.fog_color_density[3] = sc.fog_density;
    scene_u.fog_params[0] = sc.fog_height_falloff; scene_u.fog_params[1] = sc.fog_start;
    const Float3 sky_z = sc.fog_density > 0.0f
        ? Float3{sc.fog_color.x * 0.12f, sc.fog_color.y * 0.16f, sc.fog_color.z * 0.24f}
        : Float3{0.04f, 0.06f, 0.10f};
    const Float3 sky_h = sc.fog_density > 0.0f
        ? Float3{sc.fog_color.x * 0.32f, sc.fog_color.y * 0.38f, sc.fog_color.z * 0.48f}
        : Float3{0.04f, 0.06f, 0.10f};
    scene_u.sky_zenith[0] = sky_z.x; scene_u.sky_zenith[1] = sky_z.y; scene_u.sky_zenith[2] = sky_z.z;
    scene_u.sky_zenith[3] = config_.enable_atmosphere ? 1.0f : 0.0f;
    scene_u.sky_horizon[0] = sky_h.x; scene_u.sky_horizon[1] = sky_h.y; scene_u.sky_horizon[2] = sky_h.z;
    scene_u.sky_horizon[3] = 1.0f / static_cast<float>(st->shadow_size);

    RhiFrameStats stats{};
    stats.active_backend = RhiBackendKind::Metal;

    @autoreleasepool {
        struct MtlDrawRec {
            const MtlMeshCacheEntry* mesh = nullptr;
            Mat4 model{Mat4::identity()};
            Float4 base_color{1.0f, 1.0f, 1.0f, 1.0f};
            float metallic = 0.0f;
            float roughness = 0.5f;
            float emissive = 0.0f;
            Float3 emissive_color{0.0f, 0.0f, 0.0f};
            uint8_t alpha_mode = 0u;
            float alpha_cutoff = 0.5f;
            bool cast_shadows = true;
            id<MTLTexture> albedo_tex = nil;
            id<MTLTexture> normal_tex = nil;
            id<MTLTexture> orm_tex = nil;
            id<MTLTexture> emissive_tex = nil;
            bool has_albedo = false;
            bool has_normal = false;
            bool has_orm = false;
            bool has_emissive = false;
            float dist_sq = 0.0f;
        };

        std::vector<MtlDrawRec> opaque_draws, blend_draws;
        world.each<ecs::TransformComponent, ecs::MeshRendererComponent>(
            [&](ecs::Entity e, const ecs::TransformComponent& tf, const ecs::MeshRendererComponent& mr) {
                if (!mr.visible) return;
                const MtlMeshCacheEntry* mm = ensure_metal_mesh(st, mr.mesh_asset_id, assets);
                if (!mm || mm->index_count == 0u) return;
                ++stats.total_instances;
                MtlDrawRec dr{};
                dr.mesh = mm;
                dr.model = tf.dirty ? Mat4::trs(Vec3(tf.position), tf.rotation, Vec3(tf.scale)) : tf.world_matrix;
                dr.cast_shadows = mr.cast_shadows;
                dr.albedo_tex = st->default_white_tex;
                dr.normal_tex = st->default_normal_tex;
                dr.orm_tex = st->default_orm_tex;
                dr.emissive_tex = st->default_black_tex;
                if (const auto* mc = world.get<ecs::MaterialComponent>(e)) {
                    dr.base_color = mc->base_color;
                    dr.metallic = std::clamp(mc->metallic, 0.0f, 1.0f);
                    dr.roughness = std::clamp(mc->roughness, 0.045f, 1.0f);
                    dr.emissive = std::max(0.0f, mc->emissive);
                    dr.emissive_color = mc->emissive_color;
                    dr.alpha_mode = mc->alpha_mode;
                    dr.alpha_cutoff = std::clamp(mc->alpha_cutoff, 0.0f, 1.0f);
                    if (mc->albedo_tex_id != 0u) { dr.albedo_tex = ensure_metal_texture(st, mc->albedo_tex_id, assets, false, st->default_white_tex); dr.has_albedo = (dr.albedo_tex != st->default_white_tex); }
                    if (mc->normal_tex_id != 0u) { dr.normal_tex = ensure_metal_texture(st, mc->normal_tex_id, assets, true, st->default_normal_tex); dr.has_normal = (dr.normal_tex != st->default_normal_tex); }
                    if (mc->orm_tex_id != 0u) { dr.orm_tex = ensure_metal_texture(st, mc->orm_tex_id, assets, true, st->default_orm_tex); dr.has_orm = (dr.orm_tex != st->default_orm_tex); }
                    if (mc->emissive_tex_id != 0u) { dr.emissive_tex = ensure_metal_texture(st, mc->emissive_tex_id, assets, false, st->default_black_tex); dr.has_emissive = (dr.emissive_tex != st->default_black_tex); }
                }
                const Vec3 d = dr.model.cols[3].xyz() - sc.cam_pos;
                dr.dist_sq = dot(d, d);
                if (dr.alpha_mode == static_cast<uint8_t>(ecs::AlphaMode::Blend)) blend_draws.push_back(dr);
                else opaque_draws.push_back(dr);
            });
        std::sort(blend_draws.begin(), blend_draws.end(), [](const MtlDrawRec& a, const MtlDrawRec& b) { return a.dist_sq > b.dist_sq; });

        id<MTLCommandBuffer> cb = [st->queue commandBuffer];
        if (cb == nil) {
            return std::unexpected(make_error(ErrorCode::Internal, "Failed to allocate MTLCommandBuffer"));
        }

        // 1. Shadow Pass
        {
            MTLRenderPassDescriptor* sp = [MTLRenderPassDescriptor renderPassDescriptor];
            sp.depthAttachment.texture = st->shadow_tex;
            sp.depthAttachment.loadAction = MTLLoadActionClear;
            sp.depthAttachment.storeAction = MTLStoreActionStore;
            sp.depthAttachment.clearDepth = 1.0;
            id<MTLRenderCommandEncoder> enc = [cb renderCommandEncoderWithDescriptor:sp];
            [enc setRenderPipelineState:st->shadow_pso];
            [enc setDepthStencilState:st->depth_write_state];
            [enc setFrontFacingWinding:MTLWindingCounterClockwise];
            [enc setCullMode:MTLCullModeBack];
            [enc setDepthBias:1.5f slopeScale:1.5f clamp:0.0f];
            if (sc.sun_cast_shadows) {
                for (const MtlDrawRec& dr : opaque_draws) {
                    if (!dr.cast_shadows) continue;
                    float lmvp[16]{};
                    store_mtl_mat4(light_vp * dr.model, lmvp);
                    [enc setVertexBuffer:dr.mesh->vb offset:0 atIndex:0];
                    [enc setVertexBytes:lmvp length:sizeof(lmvp) atIndex:1];
                    [enc drawIndexedPrimitives:MTLPrimitiveTypeTriangle
                                    indexCount:dr.mesh->index_count
                                     indexType:MTLIndexTypeUInt32
                                   indexBuffer:dr.mesh->ib
                             indexBufferOffset:0];
                    ++stats.shadow_draws;
                }
            }
            [enc endEncoding];
        }

        // 2. HDR Scene Pass (Sky -> Terrain -> PBR Opaque -> PBR Blend)
        {
            MTLRenderPassDescriptor* hp = [MTLRenderPassDescriptor renderPassDescriptor];
            hp.colorAttachments[0].texture = st->hdr_tex;
            hp.colorAttachments[0].loadAction = MTLLoadActionClear;
            hp.colorAttachments[0].storeAction = MTLStoreActionStore;
            hp.colorAttachments[0].clearColor = MTLClearColorMake(0.0, 0.0, 0.0, 1.0);
            hp.depthAttachment.texture = st->depth_tex;
            hp.depthAttachment.loadAction = MTLLoadActionClear;
            hp.depthAttachment.storeAction = MTLStoreActionDontCare;
            hp.depthAttachment.clearDepth = 1.0;
            id<MTLRenderCommandEncoder> enc = [cb renderCommandEncoderWithDescriptor:hp];

            // Sky
            [enc setRenderPipelineState:st->sky_pso];
            [enc setDepthStencilState:st->depth_disabled_state];
            [enc setCullMode:MTLCullModeNone];
            [enc setFragmentBytes:&scene_u length:sizeof(scene_u) atIndex:0];
            [enc drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];

            [enc setFrontFacingWinding:MTLWindingCounterClockwise];
            [enc setVertexBytes:&scene_u length:sizeof(scene_u) atIndex:1];
            [enc setFragmentBytes:&scene_u length:sizeof(scene_u) atIndex:0];
            [enc setFragmentTexture:st->shadow_tex atIndex:4];
            [enc setFragmentSamplerState:st->linear_sampler atIndex:0];
            [enc setFragmentSamplerState:st->point_sampler atIndex:1];

            // Terrain
            world.each<ecs::TransformComponent, ecs::TerrainComponent>(
                [&](ecs::Entity e, const ecs::TransformComponent& tf, const ecs::TerrainComponent& tc) {
                    if (!tc.visible) return;
                    auto td = terrain::terrain_data_from_component(tc);
                    if (!td || !td->is_valid()) return;
                    auto& tm = st->terrains[e.packed()];
                    if (tm.revision != td->revision() || tm.mesh.vb == nil) {
                        tm.revision = td->revision();
                        const uint32_t tw = td->width();
                        const uint32_t tdd = td->depth();
                        const auto& layers = td->layers();
                        std::vector<MtlTerrainVert> verts;
                        verts.reserve(static_cast<size_t>(tw) * tdd);
                        for (uint32_t iz = 0u; iz < tdd; ++iz) {
                            for (uint32_t ix = 0u; ix < tw; ++ix) {
                                const Vec3 p = td->vertex_local_pos(ix, iz);
                                const Vec3 n = td->vertex_normal(ix, iz);
                                const Float4 sp = td->splat_at(ix, iz);
                                MtlTerrainVert v{};
                                v.pos[0] = p.x; v.pos[1] = p.y; v.pos[2] = p.z;
                                v.normal[0] = n.x; v.normal[1] = n.y; v.normal[2] = n.z;
                                v.albedo[0] = layers[0].albedo.x * sp.x + layers[1].albedo.x * sp.y + layers[2].albedo.x * sp.z + layers[3].albedo.x * sp.w;
                                v.albedo[1] = layers[0].albedo.y * sp.x + layers[1].albedo.y * sp.y + layers[2].albedo.y * sp.z + layers[3].albedo.y * sp.w;
                                v.albedo[2] = layers[0].albedo.z * sp.x + layers[1].albedo.z * sp.y + layers[2].albedo.z * sp.z + layers[3].albedo.z * sp.w;
                                v.rm[0] = layers[0].roughness * sp.x + layers[1].roughness * sp.y + layers[2].roughness * sp.z + layers[3].roughness * sp.w;
                                v.rm[1] = layers[0].metallic * sp.x + layers[1].metallic * sp.y + layers[2].metallic * sp.z + layers[3].metallic * sp.w;
                                verts.push_back(v);
                            }
                        }
                        std::vector<uint32_t> idxs;
                        idxs.reserve(static_cast<size_t>(tw - 1u) * (tdd - 1u) * 6u);
                        for (uint32_t iz = 0u; iz + 1u < tdd; ++iz) {
                            for (uint32_t ix = 0u; ix + 1u < tw; ++ix) {
                                const uint32_t i00 = iz * tw + ix;
                                const uint32_t i10 = iz * tw + (ix + 1u);
                                const uint32_t i01 = (iz + 1u) * tw + ix;
                                const uint32_t i11 = (iz + 1u) * tw + (ix + 1u);
                                idxs.push_back(i00); idxs.push_back(i01); idxs.push_back(i11);
                                idxs.push_back(i00); idxs.push_back(i11); idxs.push_back(i10);
                            }
                        }
                        tm.mesh.vb = [st->device newBufferWithBytes:verts.data() length:verts.size() * sizeof(MtlTerrainVert) options:MTLResourceStorageModeShared];
                        tm.mesh.ib = [st->device newBufferWithBytes:idxs.data() length:idxs.size() * sizeof(uint32_t) options:MTLResourceStorageModeShared];
                        tm.mesh.index_count = static_cast<uint32_t>(idxs.size());
                    }
                    if (tm.mesh.vb != nil && tm.mesh.ib != nil && tm.mesh.index_count > 0u) {
                        float offset[4] = {tf.position.x, tf.position.y, tf.position.z, 0.0f};
                        [enc setRenderPipelineState:st->terrain_pso];
                        [enc setDepthStencilState:st->depth_write_state];
                        [enc setCullMode:MTLCullModeBack];
                        [enc setVertexBuffer:tm.mesh.vb offset:0 atIndex:0];
                        [enc setVertexBytes:offset length:sizeof(offset) atIndex:2];
                        [enc drawIndexedPrimitives:MTLPrimitiveTypeTriangle
                                        indexCount:tm.mesh.index_count
                                         indexType:MTLIndexTypeUInt32
                                       indexBuffer:tm.mesh.ib
                                 indexBufferOffset:0];
                        ++stats.visible_draws;
                        stats.triangles_rendered += tm.mesh.index_count / 3u;
                    }
                });

            auto submit_mtl_pbr = [&](const MtlDrawRec& dr) {
                MtlDrawUniforms du{};
                store_mtl_mat4(dr.model, du.model);
                store_mtl_normal_mat4(dr.model, du.normal_mat);
                du.base_color[0] = dr.base_color.x; du.base_color[1] = dr.base_color.y;
                du.base_color[2] = dr.base_color.z; du.base_color[3] = dr.base_color.w;
                du.pbr_params[0] = dr.metallic; du.pbr_params[1] = dr.roughness;
                du.pbr_params[2] = dr.emissive; du.pbr_params[3] = dr.alpha_cutoff;
                du.emissive_color[0] = dr.emissive_color.x; du.emissive_color[1] = dr.emissive_color.y;
                du.emissive_color[2] = dr.emissive_color.z; du.emissive_color[3] = dr.has_emissive ? 1.0f : 0.0f;
                du.tex_flags[0] = dr.has_albedo ? 1u : 0u;
                du.tex_flags[1] = dr.has_normal ? 1u : 0u;
                du.tex_flags[2] = dr.has_orm ? 1u : 0u;
                du.tex_flags[3] = dr.alpha_mode;
                [enc setVertexBuffer:dr.mesh->vb offset:0 atIndex:0];
                [enc setVertexBytes:&du length:sizeof(du) atIndex:2];
                [enc setFragmentBytes:&du length:sizeof(du) atIndex:1];
                [enc setFragmentTexture:dr.albedo_tex atIndex:0];
                [enc setFragmentTexture:dr.normal_tex atIndex:1];
                [enc setFragmentTexture:dr.orm_tex atIndex:2];
                [enc setFragmentTexture:dr.emissive_tex atIndex:3];
                [enc drawIndexedPrimitives:MTLPrimitiveTypeTriangle
                                indexCount:dr.mesh->index_count
                                 indexType:MTLIndexTypeUInt32
                               indexBuffer:dr.mesh->ib
                         indexBufferOffset:0];
                ++stats.visible_draws;
                stats.triangles_rendered += dr.mesh->index_count / 3u;
            };

            [enc setRenderPipelineState:st->pbr_opaque_pso];
            [enc setDepthStencilState:st->depth_write_state];
            [enc setCullMode:MTLCullModeBack];
            for (const MtlDrawRec& dr : opaque_draws) submit_mtl_pbr(dr);

            if (!blend_draws.empty()) {
                [enc setRenderPipelineState:st->pbr_blend_pso];
                [enc setDepthStencilState:st->depth_readonly_state];
                [enc setCullMode:MTLCullModeNone];
                for (const MtlDrawRec& dr : blend_draws) submit_mtl_pbr(dr);
            }
            [enc endEncoding];
        }

        // 3. LDR Tonemap + Optional UI Pass into MTLStorageModeShared target
        {
            MTLRenderPassDescriptor* lp = [MTLRenderPassDescriptor renderPassDescriptor];
            lp.colorAttachments[0].texture = st->ldr_tex;
            lp.colorAttachments[0].loadAction = MTLLoadActionDontCare;
            lp.colorAttachments[0].storeAction = MTLStoreActionStore;
            id<MTLRenderCommandEncoder> enc = [cb renderCommandEncoderWithDescriptor:lp];
            float exp_params[4] = {config_.exposure, 0.0f, 0.0f, 0.0f};
            [enc setRenderPipelineState:st->tonemap_pso];
            [enc setCullMode:MTLCullModeNone];
            [enc setFragmentBytes:exp_params length:sizeof(exp_params) atIndex:0];
            [enc setFragmentTexture:st->hdr_tex atIndex:0];
            [enc setFragmentSamplerState:st->linear_sampler atIndex:0];
            [enc drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];

            // Optional UI Overlay pass over LDR target
            if (ui_overlay_ != nullptr && !ui_overlay_->commands.empty() &&
                !ui_overlay_->vertices.empty() && !ui_overlay_->indices.empty()) {
                if (!ui_overlay_->sdf_atlas_r8.empty() && ui_overlay_->sdf_width > 0u && ui_overlay_->sdf_height > 0u) {
                    const uint64_t fh = hash_bytes(ui_overlay_->sdf_atlas_r8.data(), ui_overlay_->sdf_atlas_r8.size());
                    if (st->ui_font_tex == nil || st->ui_font_w != ui_overlay_->sdf_width ||
                        st->ui_font_h != ui_overlay_->sdf_height || st->ui_font_hash != fh) {
                        MTLTextureDescriptor* fd = [MTLTextureDescriptor
                            texture2DDescriptorWithPixelFormat:MTLPixelFormatR8Unorm
                                                         width:ui_overlay_->sdf_width
                                                        height:ui_overlay_->sdf_height
                                                     mipmapped:NO];
                        fd.usage = MTLTextureUsageShaderRead;
                        fd.storageMode = mtl_cpu_accessible_tex_storage_mode(st->device);
                        st->ui_font_tex = [st->device newTextureWithDescriptor:fd];
                        if (st->ui_font_tex != nil) {
                            [st->ui_font_tex replaceRegion:MTLRegionMake2D(0, 0, ui_overlay_->sdf_width, ui_overlay_->sdf_height)
                                               mipmapLevel:0
                                                 withBytes:ui_overlay_->sdf_atlas_r8.data()
                                               bytesPerRow:ui_overlay_->sdf_width];
                        }
                        st->ui_font_w = ui_overlay_->sdf_width;
                        st->ui_font_h = ui_overlay_->sdf_height;
                        st->ui_font_hash = fh;
                    }
                }
                id<MTLBuffer> uvb = [st->device newBufferWithBytes:ui_overlay_->vertices.data()
                                                            length:ui_overlay_->vertices.size() * sizeof(RhiUiVertex)
                                                           options:MTLResourceStorageModeShared];
                id<MTLBuffer> uib = [st->device newBufferWithBytes:ui_overlay_->indices.data()
                                                            length:ui_overlay_->indices.size() * sizeof(uint32_t)
                                                           options:MTLResourceStorageModeShared];
                if (uvb != nil && uib != nil) {
                    float inv_vp_ui[4] = {1.0f / static_cast<float>(st->width), 1.0f / static_cast<float>(st->height), 0.0f, 0.0f};
                    [enc setRenderPipelineState:st->ui_pso];
                    [enc setVertexBuffer:uvb offset:0 atIndex:0];
                    [enc setVertexBytes:inv_vp_ui length:sizeof(inv_vp_ui) atIndex:1];
                    for (const RhiUiDrawCmd& cmd : ui_overlay_->commands) {
                        if (cmd.index_count == 0u) continue;
                        const NSUInteger x0 = static_cast<NSUInteger>(std::clamp<int32_t>(static_cast<int32_t>(std::floor(cmd.clip_x)), 0, static_cast<int32_t>(st->width)));
                        const NSUInteger y0 = static_cast<NSUInteger>(std::clamp<int32_t>(static_cast<int32_t>(std::floor(cmd.clip_y)), 0, static_cast<int32_t>(st->height)));
                        const NSUInteger x1 = static_cast<NSUInteger>(std::clamp<int32_t>(static_cast<int32_t>(std::ceil(cmd.clip_x + cmd.clip_w)), 0, static_cast<int32_t>(st->width)));
                        const NSUInteger y1 = static_cast<NSUInteger>(std::clamp<int32_t>(static_cast<int32_t>(std::ceil(cmd.clip_y + cmd.clip_h)), 0, static_cast<int32_t>(st->height)));
                        if (x0 >= x1 || y0 >= y1) continue;
                        MTLScissorRect sr{x0, y0, x1 - x0, y1 - y0};
                        [enc setScissorRect:sr];
                        id<MTLTexture> utex = st->default_white_tex;
                        if (cmd.is_sdf && st->ui_font_tex != nil) utex = st->ui_font_tex;
                        else if (cmd.texture_id != 0ULL) utex = ensure_metal_texture(st, cmd.texture_id, assets, false, st->default_white_tex);
                        [enc setFragmentTexture:utex atIndex:0];
                        [enc drawIndexedPrimitives:MTLPrimitiveTypeTriangle
                                        indexCount:cmd.index_count
                                         indexType:MTLIndexTypeUInt32
                                       indexBuffer:uib
                                 indexBufferOffset:static_cast<NSUInteger>(cmd.index_offset) * sizeof(uint32_t)];
                    }
                }
            }
            [enc endEncoding];
        }

#if !TARGET_OS_IPHONE
        if (st->ldr_tex.storageMode == MTLStorageModeManaged) {
            id<MTLBlitCommandEncoder> blit = [cb blitCommandEncoder];
            [blit synchronizeResource:st->ldr_tex];
            [blit endEncoding];
        }
#endif

        [cb commit];
        [cb waitUntilCompleted];
    }

    const auto t1 = std::chrono::steady_clock::now();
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
    [st->ldr_tex getBytes:out_rgba8.data()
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
