#include "stratum/rhi/d3d12_rhi_backend.hpp"
#include "stratum/rhi/backend_plan.hpp"
#include "stratum/assets/mesh.hpp"
#include "stratum/assets/texture_compress.hpp"
#include "stratum/core/hash.hpp"
#include "stratum/core/memory.hpp"
#include "stratum/ecs/components.hpp"
#include "stratum/terrain/terrain_data.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstring>
#include <format>
#include <unordered_map>

#if defined(_WIN32) && defined(STRATUM_ENABLE_D3D12)
#include <d3d12.h>
#include <d3dcommon.h>
#include <dxgi1_6.h>
#include <wrl/client.h>
#endif

namespace stratum::rhi {

D3d12DxgiFormat to_dxgi_format(RhiPixelFormat fmt) noexcept {
    switch (fmt) {
        case RhiPixelFormat::RGBA8_UNORM:       return D3d12DxgiFormat::R8G8B8A8_Unorm;
        case RhiPixelFormat::RGBA8_SRGB:        return D3d12DxgiFormat::R8G8B8A8_Unorm_Srgb;
        case RhiPixelFormat::BGRA8_UNORM:       return D3d12DxgiFormat::B8G8R8A8_Unorm;
        case RhiPixelFormat::RGBA16_FLOAT:      return D3d12DxgiFormat::R16G16B16A16_Float;
        case RhiPixelFormat::RG16_FLOAT:        return D3d12DxgiFormat::R16G16_Float;
        case RhiPixelFormat::RG16_UINT:         return D3d12DxgiFormat::R16G16_Uint;
        case RhiPixelFormat::R32_FLOAT:         return D3d12DxgiFormat::R32_Float;
        case RhiPixelFormat::D32_FLOAT:         return D3d12DxgiFormat::D32_Float;
        case RhiPixelFormat::D24_UNORM_S8_UINT: return D3d12DxgiFormat::D24_Unorm_S8_Uint;
        case RhiPixelFormat::BC1_UNORM:         return D3d12DxgiFormat::BC1_Unorm;
        case RhiPixelFormat::BC1_SRGB:          return D3d12DxgiFormat::BC1_Unorm_Srgb;
        case RhiPixelFormat::BC3_UNORM:         return D3d12DxgiFormat::BC3_Unorm;
        case RhiPixelFormat::BC3_SRGB:          return D3d12DxgiFormat::BC3_Unorm_Srgb;
        case RhiPixelFormat::BC5_UNORM:         return D3d12DxgiFormat::BC5_Unorm;
        case RhiPixelFormat::Unknown:           return D3d12DxgiFormat::Unknown;
    }
    return D3d12DxgiFormat::Unknown;
}

Result<D3d12RootSignaturePlan> build_d3d12_root_signature_plan(const SpirvReflection& refl) {
    D3d12RootSignaturePlan plan{};

    if (refl.push_constants.has_value()) {
        const uint32_t dwords = std::max<uint32_t>(1u, (refl.push_constants->size_bytes + 3u) / 4u);
        D3d12RootParameterDesc rp{};
        rp.kind = D3d12RootParamKind::RootConstants32Bit;
        rp.shader_register = 0u;
        rp.register_space = 15u;
        rp.num_32bit_values = dwords;
        rp.dword_cost = dwords;
        plan.total_dwords += dwords;
        plan.parameters.push_back(std::move(rp));
    }

    D3d12RootParameterDesc cbv_srv_uav_table{};
    cbv_srv_uav_table.kind = D3d12RootParamKind::DescriptorTableCbvSrvUav;
    cbv_srv_uav_table.dword_cost = 1u;

    D3d12RootParameterDesc sampler_table{};
    sampler_table.kind = D3d12RootParamKind::DescriptorTableSampler;
    sampler_table.dword_cost = 1u;

    uint32_t next_b = 0u;
    uint32_t next_t = 0u;
    uint32_t next_u = 0u;
    uint32_t next_s = 0u;

    for (const SpirvResourceBinding& b : refl.bindings) {
        const uint32_t count = (b.array_size == 0u) ? UINT32_MAX : b.array_size;
        switch (b.kind) {
            case SpirvResourceKind::UniformBuffer:
                cbv_srv_uav_table.ranges.push_back(D3d12DescriptorRange{'b', next_b++, b.set, count});
                break;
            case SpirvResourceKind::StorageBuffer:
                if (b.readonly) {
                    cbv_srv_uav_table.ranges.push_back(D3d12DescriptorRange{'t', next_t++, b.set, count});
                } else {
                    cbv_srv_uav_table.ranges.push_back(D3d12DescriptorRange{'u', next_u++, b.set, count});
                }
                break;
            case SpirvResourceKind::CombinedImageSampler:
                cbv_srv_uav_table.ranges.push_back(D3d12DescriptorRange{'t', next_t++, b.set, count});
                sampler_table.ranges.push_back(D3d12DescriptorRange{'s', next_s++, b.set, 1u});
                break;
            case SpirvResourceKind::SampledImage:
            case SpirvResourceKind::AccelerationStructure:
                cbv_srv_uav_table.ranges.push_back(D3d12DescriptorRange{'t', next_t++, b.set, count});
                break;
            case SpirvResourceKind::StorageImage:
                cbv_srv_uav_table.ranges.push_back(D3d12DescriptorRange{'u', next_u++, b.set, count});
                break;
            case SpirvResourceKind::Sampler:
                sampler_table.ranges.push_back(D3d12DescriptorRange{'s', next_s++, b.set, count});
                break;
        }
    }

    if (!cbv_srv_uav_table.ranges.empty()) {
        plan.total_dwords += cbv_srv_uav_table.dword_cost;
        plan.parameters.push_back(std::move(cbv_srv_uav_table));
    }
    if (!sampler_table.ranges.empty()) {
        plan.total_dwords += sampler_table.dword_cost;
        plan.parameters.push_back(std::move(sampler_table));
    }

    plan.valid = (plan.total_dwords <= D3d12RootSignaturePlan::kMaxRootSignatureDwords);
    if (!plan.valid) {
        return std::unexpected(make_error(
            ErrorCode::ValidationError,
            std::format("D3D12 root signature exceeds 64-DWORD limit ({} DWORDs)", plan.total_dwords)));
    }
    return plan;
}

D3d12DescriptorHeapPlan build_d3d12_descriptor_heap_plan(
    const SpirvReflection& refl,
    uint32_t rtv_count,
    uint32_t dsv_count) noexcept {
    D3d12DescriptorHeapPlan hp{};
    hp.rtv_count = rtv_count;
    hp.dsv_count = dsv_count;
    for (const SpirvResourceBinding& b : refl.bindings) {
        const uint32_t cnt = (b.array_size == 0u) ? 64u : b.array_size;
        if (b.kind == SpirvResourceKind::Sampler) {
            hp.sampler_count += cnt;
        } else if (b.kind == SpirvResourceKind::CombinedImageSampler) {
            hp.cbv_srv_uav_count += cnt;
            hp.sampler_count += 1u;
        } else {
            hp.cbv_srv_uav_count += cnt;
        }
    }
    return hp;
}

D3d12PsoDescPlan build_stratum_pbr_d3d12_pso_plan(bool alpha_blend) {
    D3d12PsoDescPlan pso{};
    pso.vertex_stride_bytes = 24u;
    pso.input_layout = {
        {"POSITION", 0u, 0u, 12u},
        {"TEXCOORD", 0u, 12u, 4u}, // packed normal_oct
        {"TEXCOORD", 1u, 16u, 4u}, // packed tangent_oct
        {"TEXCOORD", 2u, 20u, 4u}  // packed half2 uv
    };
    pso.rtv_format = D3d12DxgiFormat::R16G16B16A16_Float;
    pso.dsv_format = D3d12DxgiFormat::D32_Float;
    pso.depth_test = true;
    pso.depth_write = !alpha_blend;
    pso.alpha_blend = alpha_blend;
    pso.front_counter_clockwise = true;
    pso.cull_back = !alpha_blend;
    return pso;
}

bool is_valid_d3d12_transition(const D3d12BarrierTransition& tr) noexcept {
    if (tr.before == D3d12ResourceState::RaytracingAccelerationStructure &&
        tr.after != D3d12ResourceState::RaytracingAccelerationStructure) {
        return false; // DX12 spec: AS buffers stay in RAYTRACING_ACCELERATION_STRUCTURE state
    }
    if (tr.after == D3d12ResourceState::RaytracingAccelerationStructure &&
        tr.before != D3d12ResourceState::RaytracingAccelerationStructure) {
        return false;
    }
    return true;
}

#if defined(_WIN32) && defined(STRATUM_ENABLE_D3D12)

namespace {

using PFN_D3DCompile = HRESULT (WINAPI*)(
    LPCVOID pSrcData, SIZE_T SrcDataSize, LPCSTR pSourceName,
    const D3D_SHADER_MACRO* pDefines, ID3DInclude* pInclude,
    LPCSTR pEntrypoint, LPCSTR pTarget, UINT Flags1, UINT Flags2,
    ID3DBlob** ppCode, ID3DBlob** ppErrorMsgs);

struct alignas(256) D3d12SceneCbData {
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

struct alignas(256) D3d12DrawCbData {
    float model[16]{};
    float normal_mat[16]{};
    float base_color[4]{};
    float pbr_params[4]{};
    float emissive_color[4]{};
    uint32_t tex_flags[4]{};
};

struct alignas(256) D3d12Vec4CbData {
    float v[4]{};
};

struct alignas(256) D3d12Mat4CbData {
    float m[16]{};
};
static_assert(sizeof(D3d12Mat4CbData) == 256u);

struct D3d12TerrainVertex {
    float pos[3];
    float normal[3];
    float albedo[3];
    float rm[2];
};

struct D3d12MeshRes {
    Microsoft::WRL::ComPtr<ID3D12Resource> vb;
    Microsoft::WRL::ComPtr<ID3D12Resource> ib;
    D3D12_VERTEX_BUFFER_VIEW vbv{};
    D3D12_INDEX_BUFFER_VIEW ibv{};
    uint32_t index_count = 0u;
};

struct D3d12TerrainRes {
    uint64_t revision = 0u;
    D3d12MeshRes mesh{};
};

struct D3d12TexRes {
    Microsoft::WRL::ComPtr<ID3D12Resource> resource;
    uint32_t srv_index = 0u;
};

D3D12_HEAP_PROPERTIES make_heap_props(D3D12_HEAP_TYPE type) noexcept {
    D3D12_HEAP_PROPERTIES p{};
    p.Type = type;
    p.CPUPageProperty = D3D12_CPU_PAGE_PROPERTY_UNKNOWN;
    p.MemoryPoolPreference = D3D12_MEMORY_POOL_UNKNOWN;
    p.CreationNodeMask = 1u;
    p.VisibleNodeMask = 1u;
    return p;
}

D3D12_RESOURCE_DESC make_buf_desc(uint64_t bytes) noexcept {
    D3D12_RESOURCE_DESC d{};
    d.Dimension = D3D12_RESOURCE_DIMENSION_BUFFER;
    d.Alignment = 0u;
    d.Width = std::max<uint64_t>(bytes, 256ULL);
    d.Height = 1u;
    d.DepthOrArraySize = 1u;
    d.MipLevels = 1u;
    d.Format = DXGI_FORMAT_UNKNOWN;
    d.SampleDesc.Count = 1u;
    d.Layout = D3D12_TEXTURE_LAYOUT_ROW_MAJOR;
    return d;
}

D3D12_RESOURCE_DESC make_tex2d_desc(DXGI_FORMAT fmt, uint32_t w, uint32_t h, D3D12_RESOURCE_FLAGS flags) noexcept {
    D3D12_RESOURCE_DESC d{};
    d.Dimension = D3D12_RESOURCE_DIMENSION_TEXTURE2D;
    d.Width = std::max(1u, w);
    d.Height = std::max(1u, h);
    d.DepthOrArraySize = 1u;
    d.MipLevels = 1u;
    d.Format = fmt;
    d.SampleDesc.Count = 1u;
    d.Layout = D3D12_TEXTURE_LAYOUT_UNKNOWN;
    d.Flags = flags;
    return d;
}

D3D12_RESOURCE_BARRIER make_transition(ID3D12Resource* res, D3D12_RESOURCE_STATES before, D3D12_RESOURCE_STATES after) noexcept {
    D3D12_RESOURCE_BARRIER b{};
    b.Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
    b.Transition.pResource = res;
    b.Transition.Subresource = D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES;
    b.Transition.StateBefore = before;
    b.Transition.StateAfter = after;
    return b;
}

void store_mat4_col_major(const Mat4& m, float out[16]) noexcept {
    std::memcpy(out, &m.cols[0].x, sizeof(float) * 16u);
}

void store_normal_mat4(const Mat4& wm, float out[16]) noexcept {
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

struct D3d12NativeState {
    static constexpr uint32_t kMaxSrvSlots = 2048u;
    static constexpr uint32_t kSrvShadow = 0u;
    static constexpr uint32_t kSrvHdr = 1u;
    static constexpr uint32_t kSrvDefaultWhite = 2u;
    static constexpr uint32_t kSrvDefaultNormal = 3u;
    static constexpr uint32_t kSrvDefaultOrm = 4u;
    static constexpr uint32_t kSrvDefaultBlack = 5u;
    static constexpr uint32_t kSrvUiFont = 6u;
    static constexpr uint32_t kSrvDynamicStart = 16u;
    static constexpr uint64_t kUploadRingBytes = 16ULL * 1024ULL * 1024ULL;

    HMODULE d3dcompiler_mod = nullptr;
    PFN_D3DCompile d3d_compile = nullptr;

    Microsoft::WRL::ComPtr<IDXGIFactory6> factory;
    Microsoft::WRL::ComPtr<IDXGIAdapter1> adapter;
    Microsoft::WRL::ComPtr<ID3D12Device> device;
    Microsoft::WRL::ComPtr<ID3D12CommandQueue> queue;
    Microsoft::WRL::ComPtr<ID3D12CommandAllocator> allocator;
    Microsoft::WRL::ComPtr<ID3D12GraphicsCommandList> cmd_list;

    Microsoft::WRL::ComPtr<ID3D12DescriptorHeap> rtv_heap;
    Microsoft::WRL::ComPtr<ID3D12DescriptorHeap> dsv_heap;
    Microsoft::WRL::ComPtr<ID3D12DescriptorHeap> srv_heap;
    Microsoft::WRL::ComPtr<ID3D12DescriptorHeap> sampler_heap;
    uint32_t rtv_inc = 0u;
    uint32_t dsv_inc = 0u;
    uint32_t srv_inc = 0u;
    uint32_t sampler_inc = 0u;
    uint32_t next_srv_slot = kSrvDynamicStart;

    Microsoft::WRL::ComPtr<ID3D12RootSignature> root_sig;
    Microsoft::WRL::ComPtr<ID3D12PipelineState> shadow_pso;
    Microsoft::WRL::ComPtr<ID3D12PipelineState> sky_pso;
    Microsoft::WRL::ComPtr<ID3D12PipelineState> pbr_opaque_pso;
    Microsoft::WRL::ComPtr<ID3D12PipelineState> pbr_blend_pso;
    Microsoft::WRL::ComPtr<ID3D12PipelineState> terrain_pso;
    Microsoft::WRL::ComPtr<ID3D12PipelineState> tonemap_pso;
    Microsoft::WRL::ComPtr<ID3D12PipelineState> ui_pso;

    Microsoft::WRL::ComPtr<ID3D12Resource> hdr_rt;
    Microsoft::WRL::ComPtr<ID3D12Resource> depth_rt;
    Microsoft::WRL::ComPtr<ID3D12Resource> shadow_rt;
    Microsoft::WRL::ComPtr<ID3D12Resource> ldr_rt;
    Microsoft::WRL::ComPtr<ID3D12Resource> readback_buf;
    uint64_t readback_row_pitch = 0ULL;
    uint64_t readback_total_bytes = 0ULL;
    uint32_t target_w = 0u;
    uint32_t target_h = 0u;
    uint32_t shadow_size = 1024u;

    Microsoft::WRL::ComPtr<ID3D12Resource> upload_ring;
    uint8_t* upload_mapped = nullptr;
    uint64_t upload_cursor = 0ULL;

    std::unordered_map<uint64_t, D3d12MeshRes> meshes;
    std::unordered_map<uint64_t, D3d12TerrainRes> terrains;
    std::unordered_map<uint64_t, D3d12TexRes> textures;
    std::array<Microsoft::WRL::ComPtr<ID3D12Resource>, 4> default_textures;
    Microsoft::WRL::ComPtr<ID3D12Resource> ui_font_tex;
    uint64_t ui_font_hash = 0ULL;
    uint32_t ui_font_w = 0u;
    uint32_t ui_font_h = 0u;
    std::vector<Microsoft::WRL::ComPtr<ID3D12Resource>> frame_staging_keepalive;

    Microsoft::WRL::ComPtr<ID3D12Fence> fence;
    HANDLE fence_event = nullptr;
    uint64_t fence_value = 0ULL;

    const RhiUiOverlayData* ui_overlay = nullptr;
    DebugViewMode debug_mode = DebugViewMode::Lit;

    D3D12_CPU_DESCRIPTOR_HANDLE rtv_cpu(uint32_t idx) const noexcept {
        D3D12_CPU_DESCRIPTOR_HANDLE h = rtv_heap->GetCPUDescriptorHandleForHeapStart();
        h.ptr += static_cast<SIZE_T>(idx) * rtv_inc;
        return h;
    }
    D3D12_CPU_DESCRIPTOR_HANDLE dsv_cpu(uint32_t idx) const noexcept {
        D3D12_CPU_DESCRIPTOR_HANDLE h = dsv_heap->GetCPUDescriptorHandleForHeapStart();
        h.ptr += static_cast<SIZE_T>(idx) * dsv_inc;
        return h;
    }
    D3D12_CPU_DESCRIPTOR_HANDLE srv_cpu(uint32_t idx) const noexcept {
        D3D12_CPU_DESCRIPTOR_HANDLE h = srv_heap->GetCPUDescriptorHandleForHeapStart();
        h.ptr += static_cast<SIZE_T>(idx) * srv_inc;
        return h;
    }
    D3D12_GPU_DESCRIPTOR_HANDLE srv_gpu(uint32_t idx) const noexcept {
        D3D12_GPU_DESCRIPTOR_HANDLE h = srv_heap->GetGPUDescriptorHandleForHeapStart();
        h.ptr += static_cast<UINT64>(idx) * srv_inc;
        return h;
    }

    uint64_t alloc_upload(const void* data, uint64_t size, uint64_t align = 256ULL) noexcept {
        const uint64_t aligned = (upload_cursor + (align - 1ULL)) & ~(align - 1ULL);
        if (aligned + size > kUploadRingBytes || !upload_mapped) return UINT64_MAX;
        if (data && size > 0ULL) {
            std::memcpy(upload_mapped + aligned, data, static_cast<size_t>(size));
        }
        upload_cursor = aligned + size;
        return upload_ring->GetGPUVirtualAddress() + aligned;
    }

    void wait_gpu() noexcept {
        if (!queue || !fence || !fence_event) return;
        const uint64_t sig = ++fence_value;
        if (SUCCEEDED(queue->Signal(fence.Get(), sig))) {
            if (fence->GetCompletedValue() < sig) {
                (void)fence->SetEventOnCompletion(sig, fence_event);
                ::WaitForSingleObject(fence_event, INFINITE);
            }
        }
    }

    Result<Microsoft::WRL::ComPtr<ID3DBlob>> compile_hlsl(std::string_view src, const char* entry, const char* target) {
        if (!d3d_compile) {
            return std::unexpected(make_error(ErrorCode::Internal, "d3dcompiler_47.dll D3DCompile unavailable"));
        }
        Microsoft::WRL::ComPtr<ID3DBlob> code;
        Microsoft::WRL::ComPtr<ID3DBlob> errs;
        // D3DCOMPILE_OPTIMIZATION_LEVEL2 == (1u << 14u) without requiring <d3dcompiler.h>
        constexpr UINT kD3dCompileOptLevel2 = (1u << 14u);
        const HRESULT hr = d3d_compile(
            src.data(), src.size(), entry, nullptr, nullptr, entry, target,
            kD3dCompileOptLevel2, 0u, &code, &errs);
        if (FAILED(hr) || !code) {
            std::string msg = "D3DCompile failed";
            if (errs && errs->GetBufferPointer()) {
                msg += ": ";
                msg.append(static_cast<const char*>(errs->GetBufferPointer()), errs->GetBufferSize());
            }
            return std::unexpected(make_error(ErrorCode::ValidationError, msg));
        }
        return code;
    }

    Status create_targets(uint32_t w, uint32_t h, uint32_t sres) {
        wait_gpu();
        hdr_rt.Reset();
        depth_rt.Reset();
        shadow_rt.Reset();
        ldr_rt.Reset();
        readback_buf.Reset();

        target_w = std::max(1u, w);
        target_h = std::max(1u, h);
        shadow_size = std::clamp(sres, 256u, 2048u);

        const auto def_heap = make_heap_props(D3D12_HEAP_TYPE_DEFAULT);
        D3D12_CLEAR_VALUE clear_hdr{};
        clear_hdr.Format = DXGI_FORMAT_R16G16B16A16_FLOAT;
        D3D12_CLEAR_VALUE clear_ldr{};
        clear_ldr.Format = DXGI_FORMAT_R8G8B8A8_UNORM;
        D3D12_CLEAR_VALUE clear_depth{};
        clear_depth.Format = DXGI_FORMAT_D32_FLOAT;
        clear_depth.DepthStencil.Depth = 1.0f;

        const auto hdr_desc = make_tex2d_desc(DXGI_FORMAT_R16G16B16A16_FLOAT, target_w, target_h, D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET);
        const auto depth_desc = make_tex2d_desc(DXGI_FORMAT_D32_FLOAT, target_w, target_h, D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL);
        const auto sh_desc = make_tex2d_desc(DXGI_FORMAT_R32_TYPELESS, shadow_size, shadow_size, D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL);
        const auto ldr_desc = make_tex2d_desc(DXGI_FORMAT_R8G8B8A8_UNORM, target_w, target_h, D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET);

        if (FAILED(device->CreateCommittedResource(&def_heap, D3D12_HEAP_FLAG_NONE, &hdr_desc, D3D12_RESOURCE_STATE_COMMON, &clear_hdr, IID_PPV_ARGS(&hdr_rt))) ||
            FAILED(device->CreateCommittedResource(&def_heap, D3D12_HEAP_FLAG_NONE, &depth_desc, D3D12_RESOURCE_STATE_COMMON, &clear_depth, IID_PPV_ARGS(&depth_rt))) ||
            FAILED(device->CreateCommittedResource(&def_heap, D3D12_HEAP_FLAG_NONE, &sh_desc, D3D12_RESOURCE_STATE_COMMON, &clear_depth, IID_PPV_ARGS(&shadow_rt))) ||
            FAILED(device->CreateCommittedResource(&def_heap, D3D12_HEAP_FLAG_NONE, &ldr_desc, D3D12_RESOURCE_STATE_COMMON, &clear_ldr, IID_PPV_ARGS(&ldr_rt)))) {
            return std::unexpected(make_error(ErrorCode::Internal, "Failed creating D3D12 offscreen render targets"));
        }

        const uint64_t raw_row = static_cast<uint64_t>(target_w) * 4ULL;
        readback_row_pitch = (raw_row + (D3D12_TEXTURE_DATA_PITCH_ALIGNMENT - 1ULL)) &
                             ~(static_cast<uint64_t>(D3D12_TEXTURE_DATA_PITCH_ALIGNMENT) - 1ULL);
        readback_total_bytes = readback_row_pitch * static_cast<uint64_t>(target_h);
        const auto rb_heap = make_heap_props(D3D12_HEAP_TYPE_READBACK);
        const auto rb_desc = make_buf_desc(readback_total_bytes);
        if (FAILED(device->CreateCommittedResource(&rb_heap, D3D12_HEAP_FLAG_NONE, &rb_desc, D3D12_RESOURCE_STATE_COPY_DEST, nullptr, IID_PPV_ARGS(&readback_buf)))) {
            return std::unexpected(make_error(ErrorCode::Internal, "Failed creating D3D12 readback buffer"));
        }

        device->CreateRenderTargetView(hdr_rt.Get(), nullptr, rtv_cpu(0u));
        device->CreateRenderTargetView(ldr_rt.Get(), nullptr, rtv_cpu(1u));

        D3D12_DEPTH_STENCIL_VIEW_DESC dsv_d{};
        dsv_d.Format = DXGI_FORMAT_D32_FLOAT;
        dsv_d.ViewDimension = D3D12_DSV_DIMENSION_TEXTURE2D;
        device->CreateDepthStencilView(depth_rt.Get(), &dsv_d, dsv_cpu(0u));
        device->CreateDepthStencilView(shadow_rt.Get(), &dsv_d, dsv_cpu(1u));

        D3D12_SHADER_RESOURCE_VIEW_DESC sh_srv{};
        sh_srv.Shader4ComponentMapping = D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING;
        sh_srv.Format = DXGI_FORMAT_R32_FLOAT;
        sh_srv.ViewDimension = D3D12_SRV_DIMENSION_TEXTURE2D;
        sh_srv.Texture2D.MipLevels = 1u;
        device->CreateShaderResourceView(shadow_rt.Get(), &sh_srv, srv_cpu(kSrvShadow));

        D3D12_SHADER_RESOURCE_VIEW_DESC hdr_srv{};
        hdr_srv.Shader4ComponentMapping = D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING;
        hdr_srv.Format = DXGI_FORMAT_R16G16B16A16_FLOAT;
        hdr_srv.ViewDimension = D3D12_SRV_DIMENSION_TEXTURE2D;
        hdr_srv.Texture2D.MipLevels = 1u;
        device->CreateShaderResourceView(hdr_rt.Get(), &hdr_srv, srv_cpu(kSrvHdr));
        return {};
    }

    Status create_pipelines() {
        // Root signature:
        // [0] CBV b0 (Scene / Shadow / Tonemap / UI)
        // [1] CBV b1 (Draw / Terrain)
        // [2..6] SRV descriptor tables t0..t4 (1 descriptor each for flexible texture binding)
        // [7] Static samplers s0 (linear wrap), s1 (point clamp)
        D3D12_DESCRIPTOR_RANGE srv_ranges[5]{};
        D3D12_ROOT_PARAMETER params[7]{};
        params[0].ParameterType = D3D12_ROOT_PARAMETER_TYPE_CBV;
        params[0].Descriptor.ShaderRegister = 0u;
        params[0].ShaderVisibility = D3D12_SHADER_VISIBILITY_ALL;

        params[1].ParameterType = D3D12_ROOT_PARAMETER_TYPE_CBV;
        params[1].Descriptor.ShaderRegister = 1u;
        params[1].ShaderVisibility = D3D12_SHADER_VISIBILITY_ALL;

        for (uint32_t i = 0u; i < 5u; ++i) {
            srv_ranges[i].RangeType = D3D12_DESCRIPTOR_RANGE_TYPE_SRV;
            srv_ranges[i].NumDescriptors = 1u;
            srv_ranges[i].BaseShaderRegister = i;
            srv_ranges[i].OffsetInDescriptorsFromTableStart = 0u;
            params[2u + i].ParameterType = D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE;
            params[2u + i].DescriptorTable.NumDescriptorRanges = 1u;
            params[2u + i].DescriptorTable.pDescriptorRanges = &srv_ranges[i];
            params[2u + i].ShaderVisibility = D3D12_SHADER_VISIBILITY_PIXEL;
        }

        D3D12_STATIC_SAMPLER_DESC samps[2]{};
        samps[0].Filter = D3D12_FILTER_MIN_MAG_MIP_LINEAR;
        samps[0].AddressU = D3D12_TEXTURE_ADDRESS_MODE_WRAP;
        samps[0].AddressV = D3D12_TEXTURE_ADDRESS_MODE_WRAP;
        samps[0].AddressW = D3D12_TEXTURE_ADDRESS_MODE_WRAP;
        samps[0].ShaderRegister = 0u;
        samps[0].ShaderVisibility = D3D12_SHADER_VISIBILITY_PIXEL;

        samps[1].Filter = D3D12_FILTER_MIN_MAG_MIP_POINT;
        samps[1].AddressU = D3D12_TEXTURE_ADDRESS_MODE_CLAMP;
        samps[1].AddressV = D3D12_TEXTURE_ADDRESS_MODE_CLAMP;
        samps[1].AddressW = D3D12_TEXTURE_ADDRESS_MODE_CLAMP;
        samps[1].ShaderRegister = 1u;
        samps[1].ShaderVisibility = D3D12_SHADER_VISIBILITY_PIXEL;

        D3D12_ROOT_SIGNATURE_DESC rs_desc{};
        rs_desc.NumParameters = 7u;
        rs_desc.pParameters = params;
        rs_desc.NumStaticSamplers = 2u;
        rs_desc.pStaticSamplers = samps;
        rs_desc.Flags = D3D12_ROOT_SIGNATURE_FLAG_ALLOW_INPUT_ASSEMBLER_INPUT_LAYOUT;

        Microsoft::WRL::ComPtr<ID3DBlob> rs_blob, rs_err;
        if (FAILED(D3D12SerializeRootSignature(&rs_desc, D3D_ROOT_SIGNATURE_VERSION_1, &rs_blob, &rs_err)) ||
            FAILED(device->CreateRootSignature(0u, rs_blob->GetBufferPointer(), rs_blob->GetBufferSize(), IID_PPV_ARGS(&root_sig)))) {
            return std::unexpected(make_error(ErrorCode::Internal, "Failed creating D3D12 root signature"));
        }

        const auto& hlsl = d3d12_embedded_hlsl_shaders();
        // Shader Model 5.1 is required by FXC (d3dcompiler_47.dll) for `register(..., space0)` syntax.
        auto sh_vs = compile_hlsl(hlsl.shadow_vs, "VSMain", "vs_5_1");
        auto sh_ps = compile_hlsl(hlsl.shadow_ps, "PSMain", "ps_5_1");
        auto sk_vs = compile_hlsl(hlsl.sky_vs, "VSMain", "vs_5_1");
        auto sk_ps = compile_hlsl(hlsl.sky_ps, "PSMain", "ps_5_1");
        auto pb_vs = compile_hlsl(hlsl.pbr_vs, "VSMain", "vs_5_1");
        auto pb_ps = compile_hlsl(hlsl.pbr_ps, "PSMain", "ps_5_1");
        auto tr_vs = compile_hlsl(hlsl.terrain_vs, "VSMain", "vs_5_1");
        auto tr_ps = compile_hlsl(hlsl.terrain_ps, "PSMain", "ps_5_1");
        auto tm_vs = compile_hlsl(hlsl.tonemap_vs, "VSMain", "vs_5_1");
        auto tm_ps = compile_hlsl(hlsl.tonemap_ps, "PSMain", "ps_5_1");
        auto ui_vs = compile_hlsl(hlsl.ui_vs, "VSMain", "vs_5_1");
        auto ui_ps = compile_hlsl(hlsl.ui_ps, "PSMain", "ps_5_1");
        if (!sh_vs || !sh_ps || !sk_vs || !sk_ps || !pb_vs || !pb_ps ||
            !tr_vs || !tr_ps || !tm_vs || !tm_ps || !ui_vs || !ui_ps) {
            return std::unexpected(make_error(ErrorCode::ValidationError, "Failed compiling embedded D3D12 HLSL shaders"));
        }

        auto base_pso = [&]() {
            D3D12_GRAPHICS_PIPELINE_STATE_DESC d{};
            d.pRootSignature = root_sig.Get();
            d.SampleMask = 0xFFFFFFFFu;
            d.PrimitiveTopologyType = D3D12_PRIMITIVE_TOPOLOGY_TYPE_TRIANGLE;
            d.SampleDesc.Count = 1u;
            d.RasterizerState.FillMode = D3D12_FILL_MODE_SOLID;
            d.RasterizerState.CullMode = D3D12_CULL_MODE_BACK;
            d.RasterizerState.FrontCounterClockwise = TRUE;
            d.RasterizerState.DepthClipEnable = TRUE;
            d.BlendState.RenderTarget[0].RenderTargetWriteMask = D3D12_COLOR_WRITE_ENABLE_ALL;
            return d;
        };

        const D3D12_INPUT_ELEMENT_DESC packed_il[4] = {
            {"POSITION", 0, DXGI_FORMAT_R32G32B32_FLOAT, 0, 0, D3D12_INPUT_CLASSIFICATION_PER_VERTEX_DATA, 0},
            {"TEXCOORD", 0, DXGI_FORMAT_R32_UINT, 0, 12, D3D12_INPUT_CLASSIFICATION_PER_VERTEX_DATA, 0},
            {"TEXCOORD", 1, DXGI_FORMAT_R32_UINT, 0, 16, D3D12_INPUT_CLASSIFICATION_PER_VERTEX_DATA, 0},
            {"TEXCOORD", 2, DXGI_FORMAT_R32_UINT, 0, 20, D3D12_INPUT_CLASSIFICATION_PER_VERTEX_DATA, 0}
        };

        // Shadow PSO
        {
            auto d = base_pso();
            d.VS = {(*sh_vs)->GetBufferPointer(), (*sh_vs)->GetBufferSize()};
            d.PS = {(*sh_ps)->GetBufferPointer(), (*sh_ps)->GetBufferSize()};
            d.InputLayout = {packed_il, 4u};
            d.NumRenderTargets = 0u;
            d.DSVFormat = DXGI_FORMAT_D32_FLOAT;
            d.DepthStencilState.DepthEnable = TRUE;
            d.DepthStencilState.DepthWriteMask = D3D12_DEPTH_WRITE_MASK_ALL;
            d.DepthStencilState.DepthFunc = D3D12_COMPARISON_FUNC_LESS;
            d.RasterizerState.DepthBias = 2;
            d.RasterizerState.SlopeScaledDepthBias = 1.5f;
            if (FAILED(device->CreateGraphicsPipelineState(&d, IID_PPV_ARGS(&shadow_pso)))) {
                return std::unexpected(make_error(ErrorCode::Internal, "CreateGraphicsPipelineState(shadow) failed"));
            }
        }
        // Sky PSO
        {
            auto d = base_pso();
            d.VS = {(*sk_vs)->GetBufferPointer(), (*sk_vs)->GetBufferSize()};
            d.PS = {(*sk_ps)->GetBufferPointer(), (*sk_ps)->GetBufferSize()};
            d.RasterizerState.CullMode = D3D12_CULL_MODE_NONE;
            d.NumRenderTargets = 1u;
            d.RTVFormats[0] = DXGI_FORMAT_R16G16B16A16_FLOAT;
            d.DSVFormat = DXGI_FORMAT_D32_FLOAT;
            if (FAILED(device->CreateGraphicsPipelineState(&d, IID_PPV_ARGS(&sky_pso)))) {
                return std::unexpected(make_error(ErrorCode::Internal, "CreateGraphicsPipelineState(sky) failed"));
            }
        }
        // PBR Opaque & Blend PSOs
        {
            auto d = base_pso();
            d.VS = {(*pb_vs)->GetBufferPointer(), (*pb_vs)->GetBufferSize()};
            d.PS = {(*pb_ps)->GetBufferPointer(), (*pb_ps)->GetBufferSize()};
            d.InputLayout = {packed_il, 4u};
            d.NumRenderTargets = 1u;
            d.RTVFormats[0] = DXGI_FORMAT_R16G16B16A16_FLOAT;
            d.DSVFormat = DXGI_FORMAT_D32_FLOAT;
            d.DepthStencilState.DepthEnable = TRUE;
            d.DepthStencilState.DepthWriteMask = D3D12_DEPTH_WRITE_MASK_ALL;
            d.DepthStencilState.DepthFunc = D3D12_COMPARISON_FUNC_LESS_EQUAL;
            if (FAILED(device->CreateGraphicsPipelineState(&d, IID_PPV_ARGS(&pbr_opaque_pso)))) {
                return std::unexpected(make_error(ErrorCode::Internal, "CreateGraphicsPipelineState(pbr_opaque) failed"));
            }
            d.DepthStencilState.DepthWriteMask = D3D12_DEPTH_WRITE_MASK_ZERO;
            d.RasterizerState.CullMode = D3D12_CULL_MODE_NONE;
            d.BlendState.RenderTarget[0].BlendEnable = TRUE;
            d.BlendState.RenderTarget[0].SrcBlend = D3D12_BLEND_SRC_ALPHA;
            d.BlendState.RenderTarget[0].DestBlend = D3D12_BLEND_INV_SRC_ALPHA;
            d.BlendState.RenderTarget[0].BlendOp = D3D12_BLEND_OP_ADD;
            d.BlendState.RenderTarget[0].SrcBlendAlpha = D3D12_BLEND_ONE;
            d.BlendState.RenderTarget[0].DestBlendAlpha = D3D12_BLEND_INV_SRC_ALPHA;
            d.BlendState.RenderTarget[0].BlendOpAlpha = D3D12_BLEND_OP_ADD;
            if (FAILED(device->CreateGraphicsPipelineState(&d, IID_PPV_ARGS(&pbr_blend_pso)))) {
                return std::unexpected(make_error(ErrorCode::Internal, "CreateGraphicsPipelineState(pbr_blend) failed"));
            }
        }
        // Terrain PSO
        {
            const D3D12_INPUT_ELEMENT_DESC terr_il[4] = {
                {"POSITION", 0, DXGI_FORMAT_R32G32B32_FLOAT, 0, 0, D3D12_INPUT_CLASSIFICATION_PER_VERTEX_DATA, 0},
                {"NORMAL", 0, DXGI_FORMAT_R32G32B32_FLOAT, 0, 12, D3D12_INPUT_CLASSIFICATION_PER_VERTEX_DATA, 0},
                {"COLOR", 0, DXGI_FORMAT_R32G32B32_FLOAT, 0, 24, D3D12_INPUT_CLASSIFICATION_PER_VERTEX_DATA, 0},
                {"TEXCOORD", 0, DXGI_FORMAT_R32G32_FLOAT, 0, 36, D3D12_INPUT_CLASSIFICATION_PER_VERTEX_DATA, 0}
            };
            auto d = base_pso();
            d.VS = {(*tr_vs)->GetBufferPointer(), (*tr_vs)->GetBufferSize()};
            d.PS = {(*tr_ps)->GetBufferPointer(), (*tr_ps)->GetBufferSize()};
            d.InputLayout = {terr_il, 4u};
            d.NumRenderTargets = 1u;
            d.RTVFormats[0] = DXGI_FORMAT_R16G16B16A16_FLOAT;
            d.DSVFormat = DXGI_FORMAT_D32_FLOAT;
            d.DepthStencilState.DepthEnable = TRUE;
            d.DepthStencilState.DepthWriteMask = D3D12_DEPTH_WRITE_MASK_ALL;
            d.DepthStencilState.DepthFunc = D3D12_COMPARISON_FUNC_LESS_EQUAL;
            if (FAILED(device->CreateGraphicsPipelineState(&d, IID_PPV_ARGS(&terrain_pso)))) {
                return std::unexpected(make_error(ErrorCode::Internal, "CreateGraphicsPipelineState(terrain) failed"));
            }
        }
        // Tonemap PSO
        {
            auto d = base_pso();
            d.VS = {(*tm_vs)->GetBufferPointer(), (*tm_vs)->GetBufferSize()};
            d.PS = {(*tm_ps)->GetBufferPointer(), (*tm_ps)->GetBufferSize()};
            d.RasterizerState.CullMode = D3D12_CULL_MODE_NONE;
            d.NumRenderTargets = 1u;
            d.RTVFormats[0] = DXGI_FORMAT_R8G8B8A8_UNORM;
            if (FAILED(device->CreateGraphicsPipelineState(&d, IID_PPV_ARGS(&tonemap_pso)))) {
                return std::unexpected(make_error(ErrorCode::Internal, "CreateGraphicsPipelineState(tonemap) failed"));
            }
        }
        // UI PSO
        {
            const D3D12_INPUT_ELEMENT_DESC ui_il[4] = {
                {"POSITION", 0, DXGI_FORMAT_R32G32_FLOAT, 0, 0, D3D12_INPUT_CLASSIFICATION_PER_VERTEX_DATA, 0},
                {"TEXCOORD", 0, DXGI_FORMAT_R32G32_FLOAT, 0, 8, D3D12_INPUT_CLASSIFICATION_PER_VERTEX_DATA, 0},
                {"COLOR", 0, DXGI_FORMAT_R32_UINT, 0, 16, D3D12_INPUT_CLASSIFICATION_PER_VERTEX_DATA, 0},
                {"TEXCOORD", 1, DXGI_FORMAT_R32_UINT, 0, 20, D3D12_INPUT_CLASSIFICATION_PER_VERTEX_DATA, 0}
            };
            auto d = base_pso();
            d.VS = {(*ui_vs)->GetBufferPointer(), (*ui_vs)->GetBufferSize()};
            d.PS = {(*ui_ps)->GetBufferPointer(), (*ui_ps)->GetBufferSize()};
            d.InputLayout = {ui_il, 4u};
            d.RasterizerState.CullMode = D3D12_CULL_MODE_NONE;
            d.NumRenderTargets = 1u;
            d.RTVFormats[0] = DXGI_FORMAT_R8G8B8A8_UNORM;
            d.BlendState.RenderTarget[0].BlendEnable = TRUE;
            d.BlendState.RenderTarget[0].SrcBlend = D3D12_BLEND_SRC_ALPHA;
            d.BlendState.RenderTarget[0].DestBlend = D3D12_BLEND_INV_SRC_ALPHA;
            d.BlendState.RenderTarget[0].BlendOp = D3D12_BLEND_OP_ADD;
            d.BlendState.RenderTarget[0].SrcBlendAlpha = D3D12_BLEND_ONE;
            d.BlendState.RenderTarget[0].DestBlendAlpha = D3D12_BLEND_INV_SRC_ALPHA;
            d.BlendState.RenderTarget[0].BlendOpAlpha = D3D12_BLEND_OP_ADD;
            if (FAILED(device->CreateGraphicsPipelineState(&d, IID_PPV_ARGS(&ui_pso)))) {
                return std::unexpected(make_error(ErrorCode::Internal, "CreateGraphicsPipelineState(ui) failed"));
            }
        }
        return {};
    }

    Microsoft::WRL::ComPtr<ID3D12Resource> upload_texture_2d(
        uint32_t w, uint32_t h, DXGI_FORMAT fmt, const uint8_t* pixels, uint32_t bpp, uint32_t srv_slot) {
        const auto def_heap = make_heap_props(D3D12_HEAP_TYPE_DEFAULT);
        const auto tdesc = make_tex2d_desc(fmt, w, h, D3D12_RESOURCE_FLAG_NONE);
        Microsoft::WRL::ComPtr<ID3D12Resource> tex;
        if (FAILED(device->CreateCommittedResource(&def_heap, D3D12_HEAP_FLAG_NONE, &tdesc, D3D12_RESOURCE_STATE_COPY_DEST, nullptr, IID_PPV_ARGS(&tex)))) {
            return nullptr;
        }
        const uint64_t src_row = static_cast<uint64_t>(w) * bpp;
        const uint64_t dst_pitch = (src_row + 255ULL) & ~255ULL;
        const uint64_t total = dst_pitch * h;
        const auto up_heap = make_heap_props(D3D12_HEAP_TYPE_UPLOAD);
        const auto up_desc = make_buf_desc(total);
        Microsoft::WRL::ComPtr<ID3D12Resource> stg;
        if (FAILED(device->CreateCommittedResource(&up_heap, D3D12_HEAP_FLAG_NONE, &up_desc, D3D12_RESOURCE_STATE_GENERIC_READ, nullptr, IID_PPV_ARGS(&stg)))) {
            return nullptr;
        }
        uint8_t* mapped = nullptr;
        if (SUCCEEDED(stg->Map(0, nullptr, reinterpret_cast<void**>(&mapped)))) {
            for (uint32_t y = 0u; y < h; ++y) {
                std::memcpy(mapped + y * dst_pitch, pixels + y * src_row, static_cast<size_t>(src_row));
            }
            stg->Unmap(0, nullptr);
        }
        D3D12_TEXTURE_COPY_LOCATION dst_loc{};
        dst_loc.pResource = tex.Get();
        dst_loc.Type = D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX;
        D3D12_TEXTURE_COPY_LOCATION src_loc{};
        src_loc.pResource = stg.Get();
        src_loc.Type = D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT;
        src_loc.PlacedFootprint.Footprint.Format = fmt;
        src_loc.PlacedFootprint.Footprint.Width = w;
        src_loc.PlacedFootprint.Footprint.Height = h;
        src_loc.PlacedFootprint.Footprint.Depth = 1u;
        src_loc.PlacedFootprint.Footprint.RowPitch = static_cast<UINT>(dst_pitch);
        cmd_list->CopyTextureRegion(&dst_loc, 0, 0, 0, &src_loc, nullptr);
        const auto bar = make_transition(tex.Get(), D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE);
        cmd_list->ResourceBarrier(1u, &bar);
        frame_staging_keepalive.push_back(std::move(stg));

        D3D12_SHADER_RESOURCE_VIEW_DESC srv{};
        srv.Shader4ComponentMapping = D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING;
        srv.Format = fmt;
        srv.ViewDimension = D3D12_SRV_DIMENSION_TEXTURE2D;
        srv.Texture2D.MipLevels = 1u;
        device->CreateShaderResourceView(tex.Get(), &srv, srv_cpu(srv_slot));
        return tex;
    }

    uint32_t ensure_texture(uint64_t tex_id, const assets::AssetRegistry& assets, bool force_linear, uint32_t fallback_slot) {
        if (tex_id == 0u) return fallback_slot;
        const uint64_t cache_key = tex_id ^ (force_linear ? 0x9E3779B97F4A7C15ULL : 0ULL);
        if (auto it = textures.find(cache_key); it != textures.end()) {
            return it->second.srv_index;
        }
        if (next_srv_slot >= kMaxSrvSlots) return fallback_slot;
        const assets::TextureData* td = assets.get_texture(tex_id);
        if (!td || td->width == 0u || td->height == 0u || !td->has_pixel_payload()) return fallback_slot;
        std::vector<uint8_t> decoded;
        const uint8_t* pixels = nullptr;
        if (!td->rgba8.empty()) {
            pixels = td->rgba8.data();
        } else if (td->is_block_compressed()) {
            auto dec = assets::decompress_texture_to_rgba8(*td, false);
            if (!dec || dec->rgba8.empty()) return fallback_slot;
            decoded = std::move(dec->rgba8);
            pixels = decoded.data();
        } else {
            return fallback_slot;
        }
        const uint32_t slot = next_srv_slot++;
        const DXGI_FORMAT fmt = (!force_linear && td->srgb) ? DXGI_FORMAT_R8G8B8A8_UNORM_SRGB : DXGI_FORMAT_R8G8B8A8_UNORM;
        auto tex = upload_texture_2d(td->width, td->height, fmt, pixels, 4u, slot);
        if (!tex) return fallback_slot;
        textures.emplace(cache_key, D3d12TexRes{std::move(tex), slot});
        return slot;
    }

    const D3d12MeshRes* ensure_mesh(uint64_t mesh_id, const assets::AssetRegistry& assets) {
        if (auto it = meshes.find(mesh_id); it != meshes.end()) return &it->second;
        const assets::MeshData* md = assets.get_mesh(mesh_id);
        if (!md || md->vertices.empty() || md->indices.empty()) return nullptr;
        D3d12MeshRes res{};
        const uint64_t vb_bytes = md->vertices.size() * sizeof(assets::PackedVertex);
        const uint64_t ib_bytes = md->indices.size() * sizeof(uint32_t);
        const auto up_heap = make_heap_props(D3D12_HEAP_TYPE_UPLOAD);
        const auto vb_desc = make_buf_desc(vb_bytes);
        const auto ib_desc = make_buf_desc(ib_bytes);
        if (FAILED(device->CreateCommittedResource(&up_heap, D3D12_HEAP_FLAG_NONE, &vb_desc, D3D12_RESOURCE_STATE_GENERIC_READ, nullptr, IID_PPV_ARGS(&res.vb))) ||
            FAILED(device->CreateCommittedResource(&up_heap, D3D12_HEAP_FLAG_NONE, &ib_desc, D3D12_RESOURCE_STATE_GENERIC_READ, nullptr, IID_PPV_ARGS(&res.ib)))) {
            return nullptr;
        }
        void* p = nullptr;
        if (SUCCEEDED(res.vb->Map(0, nullptr, &p))) { std::memcpy(p, md->vertices.data(), static_cast<size_t>(vb_bytes)); res.vb->Unmap(0, nullptr); }
        if (SUCCEEDED(res.ib->Map(0, nullptr, &p))) { std::memcpy(p, md->indices.data(), static_cast<size_t>(ib_bytes)); res.ib->Unmap(0, nullptr); }
        res.vbv = {res.vb->GetGPUVirtualAddress(), static_cast<UINT>(vb_bytes), static_cast<UINT>(sizeof(assets::PackedVertex))};
        res.ibv = {res.ib->GetGPUVirtualAddress(), static_cast<UINT>(ib_bytes), DXGI_FORMAT_R32_UINT};
        res.index_count = static_cast<uint32_t>(md->indices.size());
        auto [ins, ok] = meshes.emplace(mesh_id, std::move(res));
        (void)ok;
        return &ins->second;
    }
};

D3d12RhiBackend::~D3d12RhiBackend() {
    shutdown();
}

Status D3d12RhiBackend::init(const RhiDeviceConfig& config) {
    shutdown();
    if (config.width == 0u || config.height == 0u) {
        return std::unexpected(make_error(ErrorCode::InvalidArgument, "D3D12 dimensions must be non-zero"));
    }
    config_ = config;
    auto* st = new D3d12NativeState{};
    native_state_ = st;

    st->d3dcompiler_mod = ::LoadLibraryW(L"d3dcompiler_47.dll");
    if (st->d3dcompiler_mod) {
        st->d3d_compile = reinterpret_cast<PFN_D3DCompile>(::GetProcAddress(st->d3dcompiler_mod, "D3DCompile"));
    }
    if (!st->d3d_compile) {
        shutdown();
        return std::unexpected(make_error(ErrorCode::NotFound, "d3dcompiler_47.dll (D3DCompile) unavailable"));
    }

    if (FAILED(CreateDXGIFactory2(0, IID_PPV_ARGS(&st->factory))) ||
        FAILED(st->factory->EnumAdapterByGpuPreference(0, DXGI_GPU_PREFERENCE_HIGH_PERFORMANCE, IID_PPV_ARGS(&st->adapter))) ||
        FAILED(D3D12CreateDevice(st->adapter.Get(), D3D_FEATURE_LEVEL_12_0, IID_PPV_ARGS(&st->device)))) {
        shutdown();
        return std::unexpected(make_error(ErrorCode::Internal, "Failed initializing DXGI/D3D12 device"));
    }

    D3D12_COMMAND_QUEUE_DESC qdesc{};
    qdesc.Type = D3D12_COMMAND_LIST_TYPE_DIRECT;
    if (FAILED(st->device->CreateCommandQueue(&qdesc, IID_PPV_ARGS(&st->queue))) ||
        FAILED(st->device->CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT, IID_PPV_ARGS(&st->allocator))) ||
        FAILED(st->device->CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, st->allocator.Get(), nullptr, IID_PPV_ARGS(&st->cmd_list))) ||
        FAILED(st->device->CreateFence(0, D3D12_FENCE_FLAG_NONE, IID_PPV_ARGS(&st->fence)))) {
        shutdown();
        return std::unexpected(make_error(ErrorCode::Internal, "Failed creating D3D12 command objects/fence"));
    }
    st->fence_event = ::CreateEventW(nullptr, FALSE, FALSE, nullptr);
    if (!st->fence_event) {
        shutdown();
        return std::unexpected(make_error(ErrorCode::Internal, "Failed creating D3D12 fence completion event"));
    }

    D3D12_DESCRIPTOR_HEAP_DESC rtv_d{D3D12_DESCRIPTOR_HEAP_TYPE_RTV, 4u, D3D12_DESCRIPTOR_HEAP_FLAG_NONE, 0u};
    D3D12_DESCRIPTOR_HEAP_DESC dsv_d{D3D12_DESCRIPTOR_HEAP_TYPE_DSV, 4u, D3D12_DESCRIPTOR_HEAP_FLAG_NONE, 0u};
    D3D12_DESCRIPTOR_HEAP_DESC srv_d{D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV, D3d12NativeState::kMaxSrvSlots, D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE, 0u};
    D3D12_DESCRIPTOR_HEAP_DESC smp_d{D3D12_DESCRIPTOR_HEAP_TYPE_SAMPLER, 8u, D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE, 0u};
    if (FAILED(st->device->CreateDescriptorHeap(&rtv_d, IID_PPV_ARGS(&st->rtv_heap))) ||
        FAILED(st->device->CreateDescriptorHeap(&dsv_d, IID_PPV_ARGS(&st->dsv_heap))) ||
        FAILED(st->device->CreateDescriptorHeap(&srv_d, IID_PPV_ARGS(&st->srv_heap))) ||
        FAILED(st->device->CreateDescriptorHeap(&smp_d, IID_PPV_ARGS(&st->sampler_heap)))) {
        shutdown();
        return std::unexpected(make_error(ErrorCode::Internal, "Failed creating D3D12 descriptor heaps"));
    }
    st->rtv_inc = st->device->GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_RTV);
    st->dsv_inc = st->device->GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_DSV);
    st->srv_inc = st->device->GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV);
    st->sampler_inc = st->device->GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_SAMPLER);

    const auto up_heap = make_heap_props(D3D12_HEAP_TYPE_UPLOAD);
    const auto ring_desc = make_buf_desc(D3d12NativeState::kUploadRingBytes);
    if (FAILED(st->device->CreateCommittedResource(&up_heap, D3D12_HEAP_FLAG_NONE, &ring_desc, D3D12_RESOURCE_STATE_GENERIC_READ, nullptr, IID_PPV_ARGS(&st->upload_ring))) ||
        FAILED(st->upload_ring->Map(0, nullptr, reinterpret_cast<void**>(&st->upload_mapped)))) {
        shutdown();
        return std::unexpected(make_error(ErrorCode::Internal, "Failed creating D3D12 upload ring"));
    }

    if (auto pst = st->create_pipelines(); !pst) { shutdown(); return pst; }
    if (auto tst = st->create_targets(config_.width, config_.height, config_.shadow_map_size); !tst) { shutdown(); return tst; }

    // Upload 1x1 default white, flat-normal, default-ORM, and black textures
    const uint8_t white[4] = {255u, 255u, 255u, 255u};
    const uint8_t flat_n[4] = {128u, 128u, 255u, 255u};
    const uint8_t def_orm[4] = {255u, 255u, 0u, 255u};
    const uint8_t black[4] = {0u, 0u, 0u, 255u};
    st->default_textures[0] = st->upload_texture_2d(1u, 1u, DXGI_FORMAT_R8G8B8A8_UNORM, white, 4u, D3d12NativeState::kSrvDefaultWhite);
    st->default_textures[1] = st->upload_texture_2d(1u, 1u, DXGI_FORMAT_R8G8B8A8_UNORM, flat_n, 4u, D3d12NativeState::kSrvDefaultNormal);
    st->default_textures[2] = st->upload_texture_2d(1u, 1u, DXGI_FORMAT_R8G8B8A8_UNORM, def_orm, 4u, D3d12NativeState::kSrvDefaultOrm);
    st->default_textures[3] = st->upload_texture_2d(1u, 1u, DXGI_FORMAT_R8G8B8A8_UNORM, black, 4u, D3d12NativeState::kSrvDefaultBlack);
    st->cmd_list->Close();
    ID3D12CommandList* init_lists[] = {st->cmd_list.Get()};
    st->queue->ExecuteCommandLists(1u, init_lists);
    st->wait_gpu();
    st->frame_staging_keepalive.clear();

    DXGI_ADAPTER_DESC1 adesc{};
    st->adapter->GetDesc1(&adesc);
    std::string dname;
    for (wchar_t wc : adesc.Description) {
        if (wc == L'\0') break;
        dname.push_back((wc >= 0x20 && wc < 0x7F) ? static_cast<char>(wc) : '?');
    }
    caps_.backend = RhiBackendKind::Direct3D12;
    caps_.device_name = dname.empty() ? std::string("Direct3D 12 Hardware Adapter") : std::move(dname);
    caps_.api_version = "Direct3D 12.0 (SM 6.0)";
    caps_.driver_info = "DXGI 1.6";
    caps_.hardware_accelerated = (adesc.Flags & DXGI_ADAPTER_FLAG_SOFTWARE) == 0u;
    caps_.supports_compute = true;
    caps_.supports_bindless = true;
    caps_.supports_headless = true;
    caps_.supports_shadows = true;
    caps_.supports_textures = true;
    caps_.max_texture_dim = 16384u;
    caps_.dedicated_vram_bytes = static_cast<uint64_t>(adesc.DedicatedVideoMemory);
    initialized_ = true;
    return {};
}

void D3d12RhiBackend::shutdown() noexcept {
    if (auto* st = static_cast<D3d12NativeState*>(native_state_)) {
        st->wait_gpu();
        if (st->upload_ring && st->upload_mapped) {
            st->upload_ring->Unmap(0, nullptr);
            st->upload_mapped = nullptr;
        }
        if (st->fence_event) {
            ::CloseHandle(st->fence_event);
            st->fence_event = nullptr;
        }
        if (st->d3dcompiler_mod) {
            ::FreeLibrary(st->d3dcompiler_mod);
            st->d3dcompiler_mod = nullptr;
        }
        delete st;
        native_state_ = nullptr;
    }
    initialized_ = false;
}

Status D3d12RhiBackend::resize(uint32_t width, uint32_t height) {
    if (!initialized_ || !native_state_) {
        return std::unexpected(make_error(ErrorCode::InvalidArgument, "D3d12RhiBackend not initialized"));
    }
    if (width == 0u || height == 0u) {
        return std::unexpected(make_error(ErrorCode::InvalidArgument, "Invalid D3D12 resize dimensions"));
    }
    if (width == config_.width && height == config_.height) return {};
    auto* st = static_cast<D3d12NativeState*>(native_state_);
    if (auto res = st->create_targets(width, height, st->shadow_size); !res) return res;
    config_.width = width;
    config_.height = height;
    return {};
}

Result<RhiFrameStats> D3d12RhiBackend::render_world(const ecs::World& world, const assets::AssetRegistry& assets) {
    if (!initialized_ || !native_state_) {
        return std::unexpected(make_error(ErrorCode::InvalidArgument, "D3d12RhiBackend not initialized"));
    }
    const auto t0 = std::chrono::steady_clock::now();
    auto* st = static_cast<D3d12NativeState*>(native_state_);
    st->wait_gpu();
    st->frame_staging_keepalive.clear();
    st->upload_cursor = 0ULL;

    if (FAILED(st->allocator->Reset()) || FAILED(st->cmd_list->Reset(st->allocator.Get(), nullptr))) {
        return std::unexpected(make_error(ErrorCode::Internal, "Failed resetting D3D12 command list"));
    }

    const uint32_t w = st->target_w;
    const uint32_t h = st->target_h;
    const RhiSceneCameraAndLights sc = extract_rhi_scene_camera_and_lights(world, config_.ambient_color);
    const float aspect = static_cast<float>(w) / static_cast<float>(h);
    const Mat4 view = Mat4::look_at(sc.cam_pos, sc.cam_pos + sc.cam_fwd, sc.cam_up);
    const Mat4 proj = Mat4::perspective_vk(radians(sc.fov_deg), aspect, sc.near_z, sc.far_z);
    // Flip Y for D3D12 clip-space (+Y up vs Vulkan -Y up)
    Mat4 d3d_proj = proj;
    d3d_proj.cols[1].y = -d3d_proj.cols[1].y;
    const Mat4 view_proj = d3d_proj * view;
    const Mat4 inv_vp = view_proj.inverse();

    const Vec3 sun_l = normalize(-sc.sun_dir);
    const Vec3 sun_up = (std::abs(sun_l.y) > 0.95f) ? Vec3(0.0f, 0.0f, 1.0f) : Vec3(0.0f, 1.0f, 0.0f);
    const float ext = std::min(config_.shadow_ortho_half_extent, 32.0f);
    const Vec3 focus(0.0f, 0.0f, 0.0f);
    const Mat4 light_view = Mat4::look_at(focus + sun_l * (ext * 1.4f), focus, sun_up);
    Mat4 light_proj = Mat4::ortho_vk(-ext, ext, -ext, ext, 0.5f, ext * 3.2f);
    light_proj.cols[1].y = -light_proj.cols[1].y;
    const Mat4 light_vp = light_proj * light_view;

    D3d12SceneCbData scene_cb{};
    store_mat4_col_major(view_proj, scene_cb.view_proj);
    store_mat4_col_major(inv_vp, scene_cb.inv_view_proj);
    store_mat4_col_major(light_vp, scene_cb.light_vp);
    scene_cb.cam_pos_exposure[0] = sc.cam_pos.x; scene_cb.cam_pos_exposure[1] = sc.cam_pos.y;
    scene_cb.cam_pos_exposure[2] = sc.cam_pos.z; scene_cb.cam_pos_exposure[3] = config_.exposure;
    scene_cb.sun_dir_int[0] = sc.sun_dir.x; scene_cb.sun_dir_int[1] = sc.sun_dir.y;
    scene_cb.sun_dir_int[2] = sc.sun_dir.z; scene_cb.sun_dir_int[3] = sc.sun_intensity;
    scene_cb.sun_color_bias[0] = sc.sun_color.x; scene_cb.sun_color_bias[1] = sc.sun_color.y;
    scene_cb.sun_color_bias[2] = sc.sun_color.z; scene_cb.sun_color_bias[3] = config_.shadow_bias;
    scene_cb.ambient_shadow[0] = sc.ambient_color.x; scene_cb.ambient_shadow[1] = sc.ambient_color.y;
    scene_cb.ambient_shadow[2] = sc.ambient_color.z; scene_cb.ambient_shadow[3] = sc.sun_cast_shadows ? 1.0f : 0.0f;
    scene_cb.fog_color_density[0] = sc.fog_color.x; scene_cb.fog_color_density[1] = sc.fog_color.y;
    scene_cb.fog_color_density[2] = sc.fog_color.z; scene_cb.fog_color_density[3] = sc.fog_density;
    scene_cb.fog_params[0] = sc.fog_height_falloff; scene_cb.fog_params[1] = sc.fog_start;
    const Float3 sky_z = sc.fog_density > 0.0f
        ? Float3{sc.fog_color.x * 0.12f, sc.fog_color.y * 0.16f, sc.fog_color.z * 0.24f}
        : Float3{0.04f, 0.06f, 0.10f};
    const Float3 sky_h = sc.fog_density > 0.0f
        ? Float3{sc.fog_color.x * 0.32f, sc.fog_color.y * 0.38f, sc.fog_color.z * 0.48f}
        : Float3{0.04f, 0.06f, 0.10f};
    scene_cb.sky_zenith[0] = sky_z.x; scene_cb.sky_zenith[1] = sky_z.y; scene_cb.sky_zenith[2] = sky_z.z;
    scene_cb.sky_zenith[3] = config_.enable_atmosphere ? 1.0f : 0.0f;
    scene_cb.sky_horizon[0] = sky_h.x; scene_cb.sky_horizon[1] = sky_h.y; scene_cb.sky_horizon[2] = sky_h.z;
    scene_cb.sky_horizon[3] = 1.0f / static_cast<float>(st->shadow_size);
    const uint64_t scene_cb_gpu = st->alloc_upload(&scene_cb, sizeof(scene_cb));
    if (scene_cb_gpu == UINT64_MAX) {
        (void)st->cmd_list->Close();
        return std::unexpected(make_error(ErrorCode::Internal, "D3D12 upload ring exhausted allocating scene CBV"));
    }

    struct DrawRec {
        const D3d12MeshRes* mesh = nullptr;
        Mat4 model{Mat4::identity()};
        Float4 base_color{1.0f, 1.0f, 1.0f, 1.0f};
        float metallic = 0.0f;
        float roughness = 0.5f;
        float emissive = 0.0f;
        Float3 emissive_color{0.0f, 0.0f, 0.0f};
        uint8_t alpha_mode = 0u;
        float alpha_cutoff = 0.5f;
        bool cast_shadows = true;
        uint32_t srv_albedo = D3d12NativeState::kSrvDefaultWhite;
        uint32_t srv_normal = D3d12NativeState::kSrvDefaultNormal;
        uint32_t srv_orm = D3d12NativeState::kSrvDefaultOrm;
        uint32_t srv_emissive = D3d12NativeState::kSrvDefaultBlack;
        bool has_albedo = false;
        bool has_normal = false;
        bool has_orm = false;
        bool has_emissive = false;
        float dist_sq = 0.0f;
    };

    std::vector<DrawRec> opaque_draws, blend_draws;
    uint32_t total_instances = 0u;
    world.each<ecs::TransformComponent, ecs::MeshRendererComponent>(
        [&](ecs::Entity e, const ecs::TransformComponent& tf, const ecs::MeshRendererComponent& mr) {
            if (!mr.visible) return;
            const D3d12MeshRes* dm = st->ensure_mesh(mr.mesh_asset_id, assets);
            if (!dm || dm->index_count == 0u) return;
            ++total_instances;
            DrawRec dr{};
            dr.mesh = dm;
            dr.model = tf.dirty ? Mat4::trs(Vec3(tf.position), tf.rotation, Vec3(tf.scale)) : tf.world_matrix;
            dr.cast_shadows = mr.cast_shadows;
            if (const auto* mc = world.get<ecs::MaterialComponent>(e)) {
                dr.base_color = mc->base_color;
                dr.metallic = std::clamp(mc->metallic, 0.0f, 1.0f);
                dr.roughness = std::clamp(mc->roughness, 0.045f, 1.0f);
                dr.emissive = std::max(0.0f, mc->emissive);
                dr.emissive_color = mc->emissive_color;
                dr.alpha_mode = mc->alpha_mode;
                dr.alpha_cutoff = std::clamp(mc->alpha_cutoff, 0.0f, 1.0f);
                if (mc->albedo_tex_id != 0u) { dr.srv_albedo = st->ensure_texture(mc->albedo_tex_id, assets, false, D3d12NativeState::kSrvDefaultWhite); dr.has_albedo = (dr.srv_albedo != D3d12NativeState::kSrvDefaultWhite); }
                if (mc->normal_tex_id != 0u) { dr.srv_normal = st->ensure_texture(mc->normal_tex_id, assets, true, D3d12NativeState::kSrvDefaultNormal); dr.has_normal = (dr.srv_normal != D3d12NativeState::kSrvDefaultNormal); }
                if (mc->orm_tex_id != 0u) { dr.srv_orm = st->ensure_texture(mc->orm_tex_id, assets, true, D3d12NativeState::kSrvDefaultOrm); dr.has_orm = (dr.srv_orm != D3d12NativeState::kSrvDefaultOrm); }
                if (mc->emissive_tex_id != 0u) { dr.srv_emissive = st->ensure_texture(mc->emissive_tex_id, assets, false, D3d12NativeState::kSrvDefaultBlack); dr.has_emissive = (dr.srv_emissive != D3d12NativeState::kSrvDefaultBlack); }
            }
            const Vec3 d = dr.model.cols[3].xyz() - sc.cam_pos;
            dr.dist_sq = dot(d, d);
            if (dr.alpha_mode == static_cast<uint8_t>(ecs::AlphaMode::Blend)) blend_draws.push_back(dr);
            else opaque_draws.push_back(dr);
        });
    std::sort(blend_draws.begin(), blend_draws.end(), [](const DrawRec& a, const DrawRec& b) { return a.dist_sq > b.dist_sq; });

    RhiFrameStats stats{};
    stats.total_instances = total_instances;
    stats.active_backend = RhiBackendKind::Direct3D12;

    ID3D12DescriptorHeap* heaps[] = {st->srv_heap.Get(), st->sampler_heap.Get()};
    st->cmd_list->SetDescriptorHeaps(2u, heaps);
    st->cmd_list->SetGraphicsRootSignature(st->root_sig.Get());
    st->cmd_list->IASetPrimitiveTopology(D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST);

    // 1. Shadow Pass
    {
        const auto b = make_transition(st->shadow_rt.Get(), D3D12_RESOURCE_STATE_COMMON, D3D12_RESOURCE_STATE_DEPTH_WRITE);
        st->cmd_list->ResourceBarrier(1u, &b);
        const auto sh_dsv = st->dsv_cpu(1u);
        st->cmd_list->OMSetRenderTargets(0u, nullptr, FALSE, &sh_dsv);
        st->cmd_list->ClearDepthStencilView(sh_dsv, D3D12_CLEAR_FLAG_DEPTH, 1.0f, 0u, 0u, nullptr);
        D3D12_VIEWPORT vp{0.0f, 0.0f, static_cast<float>(st->shadow_size), static_cast<float>(st->shadow_size), 0.0f, 1.0f};
        D3D12_RECT sc_r{0, 0, static_cast<LONG>(st->shadow_size), static_cast<LONG>(st->shadow_size)};
        st->cmd_list->RSSetViewports(1u, &vp);
        st->cmd_list->RSSetScissorRects(1u, &sc_r);
        st->cmd_list->SetPipelineState(st->shadow_pso.Get());
        if (sc.sun_cast_shadows) {
            for (const DrawRec& dr : opaque_draws) {
                if (!dr.cast_shadows) continue;
                D3d12Mat4CbData sh_cb{};
                store_mat4_col_major(light_vp * dr.model, sh_cb.m);
                const uint64_t cb_gpu = st->alloc_upload(&sh_cb, sizeof(sh_cb));
                if (cb_gpu == UINT64_MAX) break;
                st->cmd_list->SetGraphicsRootConstantBufferView(0u, cb_gpu);
                st->cmd_list->IASetVertexBuffers(0u, 1u, &dr.mesh->vbv);
                st->cmd_list->IASetIndexBuffer(&dr.mesh->ibv);
                st->cmd_list->DrawIndexedInstanced(dr.mesh->index_count, 1u, 0u, 0, 0u);
                ++stats.shadow_draws;
            }
        }
        const auto b2 = make_transition(st->shadow_rt.Get(), D3D12_RESOURCE_STATE_DEPTH_WRITE, D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE);
        st->cmd_list->ResourceBarrier(1u, &b2);
    }

    // 2. HDR Scene Pass (Sky -> PBR Opaque -> PBR Blend)
    {
        D3D12_RESOURCE_BARRIER bars[2] = {
            make_transition(st->hdr_rt.Get(), D3D12_RESOURCE_STATE_COMMON, D3D12_RESOURCE_STATE_RENDER_TARGET),
            make_transition(st->depth_rt.Get(), D3D12_RESOURCE_STATE_COMMON, D3D12_RESOURCE_STATE_DEPTH_WRITE)
        };
        st->cmd_list->ResourceBarrier(2u, bars);
        const auto hdr_rtv = st->rtv_cpu(0u);
        const auto scene_dsv = st->dsv_cpu(0u);
        const float clr[4] = {0.0f, 0.0f, 0.0f, 1.0f};
        st->cmd_list->OMSetRenderTargets(1u, &hdr_rtv, FALSE, &scene_dsv);
        st->cmd_list->ClearRenderTargetView(hdr_rtv, clr, 0u, nullptr);
        st->cmd_list->ClearDepthStencilView(scene_dsv, D3D12_CLEAR_FLAG_DEPTH, 1.0f, 0u, 0u, nullptr);
        D3D12_VIEWPORT vp{0.0f, 0.0f, static_cast<float>(w), static_cast<float>(h), 0.0f, 1.0f};
        D3D12_RECT sc_r{0, 0, static_cast<LONG>(w), static_cast<LONG>(h)};
        st->cmd_list->RSSetViewports(1u, &vp);
        st->cmd_list->RSSetScissorRects(1u, &sc_r);

        st->cmd_list->SetGraphicsRootConstantBufferView(0u, scene_cb_gpu);
        st->cmd_list->SetPipelineState(st->sky_pso.Get());
        st->cmd_list->DrawInstanced(3u, 1u, 0u, 0u);

        // Terrain pass
        world.each<ecs::TransformComponent, ecs::TerrainComponent>(
            [&](ecs::Entity e, const ecs::TransformComponent& tf, const ecs::TerrainComponent& tc) {
                if (!tc.visible) return;
                auto td = terrain::terrain_data_from_component(tc);
                if (!td || !td->is_valid()) return;
                auto& tm = st->terrains[e.packed()];
                if (tm.revision != td->revision() || !tm.mesh.vb) {
                    tm.revision = td->revision();
                    const uint32_t tw = td->width(), tdd = td->depth();
                    const auto& layers = td->layers();
                    std::vector<D3d12TerrainVertex> verts;
                    verts.reserve(static_cast<size_t>(tw) * tdd);
                    for (uint32_t iz = 0u; iz < tdd; ++iz) {
                        for (uint32_t ix = 0u; ix < tw; ++ix) {
                            const Vec3 p = td->vertex_local_pos(ix, iz);
                            const Vec3 n = td->vertex_normal(ix, iz);
                            const Float4 sp = td->splat_at(ix, iz);
                            D3d12TerrainVertex v{};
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
                            const uint32_t i00 = iz * tw + ix, i10 = iz * tw + ix + 1u;
                            const uint32_t i01 = (iz + 1u) * tw + ix, i11 = (iz + 1u) * tw + ix + 1u;
                            idxs.push_back(i00); idxs.push_back(i01); idxs.push_back(i11);
                            idxs.push_back(i00); idxs.push_back(i11); idxs.push_back(i10);
                        }
                    }
                    const auto up_heap = make_heap_props(D3D12_HEAP_TYPE_UPLOAD);
                    const uint64_t vb_b = verts.size() * sizeof(D3d12TerrainVertex);
                    const uint64_t ib_b = idxs.size() * sizeof(uint32_t);
                    const auto vb_d = make_buf_desc(vb_b), ib_d = make_buf_desc(ib_b);
                    if (SUCCEEDED(st->device->CreateCommittedResource(&up_heap, D3D12_HEAP_FLAG_NONE, &vb_d, D3D12_RESOURCE_STATE_GENERIC_READ, nullptr, IID_PPV_ARGS(&tm.mesh.vb))) &&
                        SUCCEEDED(st->device->CreateCommittedResource(&up_heap, D3D12_HEAP_FLAG_NONE, &ib_d, D3D12_RESOURCE_STATE_GENERIC_READ, nullptr, IID_PPV_ARGS(&tm.mesh.ib)))) {
                        void* ptr = nullptr;
                        if (SUCCEEDED(tm.mesh.vb->Map(0, nullptr, &ptr))) { std::memcpy(ptr, verts.data(), static_cast<size_t>(vb_b)); tm.mesh.vb->Unmap(0, nullptr); }
                        if (SUCCEEDED(tm.mesh.ib->Map(0, nullptr, &ptr))) { std::memcpy(ptr, idxs.data(), static_cast<size_t>(ib_b)); tm.mesh.ib->Unmap(0, nullptr); }
                        tm.mesh.vbv = {tm.mesh.vb->GetGPUVirtualAddress(), static_cast<UINT>(vb_b), static_cast<UINT>(sizeof(D3d12TerrainVertex))};
                        tm.mesh.ibv = {tm.mesh.ib->GetGPUVirtualAddress(), static_cast<UINT>(ib_b), DXGI_FORMAT_R32_UINT};
                        tm.mesh.index_count = static_cast<uint32_t>(idxs.size());
                    }
                }
                if (tm.mesh.vb && tm.mesh.ib && tm.mesh.index_count > 0u) {
                    D3d12Vec4CbData off_cb{{tf.position.x, tf.position.y, tf.position.z, 0.0f}};
                    const uint64_t off_gpu = st->alloc_upload(&off_cb, sizeof(off_cb));
                    if (off_gpu != UINT64_MAX) {
                        st->cmd_list->SetPipelineState(st->terrain_pso.Get());
                        st->cmd_list->SetGraphicsRootConstantBufferView(1u, off_gpu);
                        st->cmd_list->SetGraphicsRootDescriptorTable(6u, st->srv_gpu(D3d12NativeState::kSrvShadow));
                        st->cmd_list->IASetVertexBuffers(0u, 1u, &tm.mesh.vbv);
                        st->cmd_list->IASetIndexBuffer(&tm.mesh.ibv);
                        st->cmd_list->DrawIndexedInstanced(tm.mesh.index_count, 1u, 0u, 0, 0u);
                        ++stats.visible_draws;
                        stats.triangles_rendered += tm.mesh.index_count / 3u;
                    }
                }
            });

        auto submit_pbr = [&](const DrawRec& dr) {
            D3d12DrawCbData dcb{};
            store_mat4_col_major(dr.model, dcb.model);
            store_normal_mat4(dr.model, dcb.normal_mat);
            dcb.base_color[0] = dr.base_color.x; dcb.base_color[1] = dr.base_color.y;
            dcb.base_color[2] = dr.base_color.z; dcb.base_color[3] = dr.base_color.w;
            dcb.pbr_params[0] = dr.metallic; dcb.pbr_params[1] = dr.roughness;
            dcb.pbr_params[2] = dr.emissive; dcb.pbr_params[3] = dr.alpha_cutoff;
            dcb.emissive_color[0] = dr.emissive_color.x; dcb.emissive_color[1] = dr.emissive_color.y;
            dcb.emissive_color[2] = dr.emissive_color.z; dcb.emissive_color[3] = dr.has_emissive ? 1.0f : 0.0f;
            dcb.tex_flags[0] = dr.has_albedo ? 1u : 0u;
            dcb.tex_flags[1] = dr.has_normal ? 1u : 0u;
            dcb.tex_flags[2] = dr.has_orm ? 1u : 0u;
            dcb.tex_flags[3] = dr.alpha_mode;
            const uint64_t cb_gpu = st->alloc_upload(&dcb, sizeof(dcb));
            if (cb_gpu == UINT64_MAX) return;
            st->cmd_list->SetGraphicsRootConstantBufferView(1u, cb_gpu);
            st->cmd_list->SetGraphicsRootDescriptorTable(2u, st->srv_gpu(dr.srv_albedo));
            st->cmd_list->SetGraphicsRootDescriptorTable(3u, st->srv_gpu(dr.srv_normal));
            st->cmd_list->SetGraphicsRootDescriptorTable(4u, st->srv_gpu(dr.srv_orm));
            st->cmd_list->SetGraphicsRootDescriptorTable(5u, st->srv_gpu(dr.srv_emissive));
            st->cmd_list->SetGraphicsRootDescriptorTable(6u, st->srv_gpu(D3d12NativeState::kSrvShadow));
            st->cmd_list->IASetVertexBuffers(0u, 1u, &dr.mesh->vbv);
            st->cmd_list->IASetIndexBuffer(&dr.mesh->ibv);
            st->cmd_list->DrawIndexedInstanced(dr.mesh->index_count, 1u, 0u, 0, 0u);
            ++stats.visible_draws;
            stats.triangles_rendered += dr.mesh->index_count / 3u;
        };

        st->cmd_list->SetPipelineState(st->pbr_opaque_pso.Get());
        for (const DrawRec& dr : opaque_draws) submit_pbr(dr);
        if (!blend_draws.empty()) {
            st->cmd_list->SetPipelineState(st->pbr_blend_pso.Get());
            for (const DrawRec& dr : blend_draws) submit_pbr(dr);
        }
    }

    // 3. Tonemap Pass -> LDR RGBA8 -> CopyTextureRegion -> READBACK buffer
    {
        D3D12_RESOURCE_BARRIER bars[2] = {
            make_transition(st->hdr_rt.Get(), D3D12_RESOURCE_STATE_RENDER_TARGET, D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE),
            make_transition(st->ldr_rt.Get(), D3D12_RESOURCE_STATE_COMMON, D3D12_RESOURCE_STATE_RENDER_TARGET)
        };
        st->cmd_list->ResourceBarrier(2u, bars);
        const auto ldr_rtv = st->rtv_cpu(1u);
        st->cmd_list->OMSetRenderTargets(1u, &ldr_rtv, FALSE, nullptr);
        D3d12Vec4CbData tm_cb{{config_.exposure, 0.0f, 0.0f, 0.0f}};
        const uint64_t tm_gpu = st->alloc_upload(&tm_cb, sizeof(tm_cb));
        if (tm_gpu != UINT64_MAX) {
            st->cmd_list->SetPipelineState(st->tonemap_pso.Get());
            st->cmd_list->SetGraphicsRootConstantBufferView(0u, tm_gpu);
            st->cmd_list->SetGraphicsRootDescriptorTable(2u, st->srv_gpu(D3d12NativeState::kSrvHdr));
            st->cmd_list->DrawInstanced(3u, 1u, 0u, 0u);
        }

        // Optional UI Overlay pass over LDR target
        if (ui_overlay_ != nullptr && !ui_overlay_->commands.empty() &&
            !ui_overlay_->vertices.empty() && !ui_overlay_->indices.empty()) {
            if (!ui_overlay_->sdf_atlas_r8.empty() && ui_overlay_->sdf_width > 0u && ui_overlay_->sdf_height > 0u) {
                const uint64_t fh = hash_bytes(ui_overlay_->sdf_atlas_r8.data(), ui_overlay_->sdf_atlas_r8.size());
                if (!st->ui_font_tex || st->ui_font_w != ui_overlay_->sdf_width ||
                    st->ui_font_h != ui_overlay_->sdf_height || st->ui_font_hash != fh) {
                    st->ui_font_tex = st->upload_texture_2d(
                        ui_overlay_->sdf_width, ui_overlay_->sdf_height, DXGI_FORMAT_R8_UNORM,
                        ui_overlay_->sdf_atlas_r8.data(), 1u, D3d12NativeState::kSrvUiFont);
                    st->ui_font_w = ui_overlay_->sdf_width;
                    st->ui_font_h = ui_overlay_->sdf_height;
                    st->ui_font_hash = fh;
                }
            }
            const uint64_t vb_bytes = ui_overlay_->vertices.size() * sizeof(RhiUiVertex);
            const uint64_t ib_bytes = ui_overlay_->indices.size() * sizeof(uint32_t);
            const uint64_t vb_gpu = st->alloc_upload(ui_overlay_->vertices.data(), vb_bytes, 16ULL);
            const uint64_t ib_gpu = st->alloc_upload(ui_overlay_->indices.data(), ib_bytes, 16ULL);
            D3d12Vec4CbData ui_cb{{1.0f / static_cast<float>(w), 1.0f / static_cast<float>(h), 0.0f, 0.0f}};
            const uint64_t ui_cb_gpu = st->alloc_upload(&ui_cb, sizeof(ui_cb));
            if (vb_gpu != UINT64_MAX && ib_gpu != UINT64_MAX && ui_cb_gpu != UINT64_MAX) {
                D3D12_VERTEX_BUFFER_VIEW vbv{vb_gpu, static_cast<UINT>(vb_bytes), static_cast<UINT>(sizeof(RhiUiVertex))};
                D3D12_INDEX_BUFFER_VIEW ibv{ib_gpu, static_cast<UINT>(ib_bytes), DXGI_FORMAT_R32_UINT};
                st->cmd_list->SetPipelineState(st->ui_pso.Get());
                st->cmd_list->SetGraphicsRootConstantBufferView(0u, ui_cb_gpu);
                st->cmd_list->IASetVertexBuffers(0u, 1u, &vbv);
                st->cmd_list->IASetIndexBuffer(&ibv);
                for (const RhiUiDrawCmd& cmd : ui_overlay_->commands) {
                    if (cmd.index_count == 0u) continue;
                    const LONG x0 = std::clamp<LONG>(static_cast<LONG>(std::floor(cmd.clip_x)), 0, static_cast<LONG>(w));
                    const LONG y0 = std::clamp<LONG>(static_cast<LONG>(std::floor(cmd.clip_y)), 0, static_cast<LONG>(h));
                    const LONG x1 = std::clamp<LONG>(static_cast<LONG>(std::ceil(cmd.clip_x + cmd.clip_w)), 0, static_cast<LONG>(w));
                    const LONG y1 = std::clamp<LONG>(static_cast<LONG>(std::ceil(cmd.clip_y + cmd.clip_h)), 0, static_cast<LONG>(h));
                    if (x0 >= x1 || y0 >= y1) continue;
                    D3D12_RECT sr{x0, y0, x1, y1};
                    st->cmd_list->RSSetScissorRects(1u, &sr);
                    uint32_t tex_slot = D3d12NativeState::kSrvDefaultWhite;
                    if (cmd.is_sdf && st->ui_font_tex) tex_slot = D3d12NativeState::kSrvUiFont;
                    else if (cmd.texture_id != 0ULL) tex_slot = st->ensure_texture(cmd.texture_id, assets, false, D3d12NativeState::kSrvDefaultWhite);
                    st->cmd_list->SetGraphicsRootDescriptorTable(2u, st->srv_gpu(tex_slot));
                    st->cmd_list->DrawIndexedInstanced(cmd.index_count, 1u, cmd.index_offset, 0, 0u);
                }
            }
        }

        D3D12_RESOURCE_BARRIER copy_bars[4] = {
            make_transition(st->ldr_rt.Get(), D3D12_RESOURCE_STATE_RENDER_TARGET, D3D12_RESOURCE_STATE_COPY_SOURCE),
            make_transition(st->hdr_rt.Get(), D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE, D3D12_RESOURCE_STATE_COMMON),
            make_transition(st->depth_rt.Get(), D3D12_RESOURCE_STATE_DEPTH_WRITE, D3D12_RESOURCE_STATE_COMMON),
            make_transition(st->shadow_rt.Get(), D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE, D3D12_RESOURCE_STATE_COMMON)
        };
        st->cmd_list->ResourceBarrier(4u, copy_bars);

        D3D12_TEXTURE_COPY_LOCATION src_loc{};
        src_loc.pResource = st->ldr_rt.Get();
        src_loc.Type = D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX;
        D3D12_TEXTURE_COPY_LOCATION dst_loc{};
        dst_loc.pResource = st->readback_buf.Get();
        dst_loc.Type = D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT;
        dst_loc.PlacedFootprint.Footprint.Format = DXGI_FORMAT_R8G8B8A8_UNORM;
        dst_loc.PlacedFootprint.Footprint.Width = w;
        dst_loc.PlacedFootprint.Footprint.Height = h;
        dst_loc.PlacedFootprint.Footprint.Depth = 1u;
        dst_loc.PlacedFootprint.Footprint.RowPitch = static_cast<UINT>(st->readback_row_pitch);
        st->cmd_list->CopyTextureRegion(&dst_loc, 0u, 0u, 0u, &src_loc, nullptr);

        const auto end_bar = make_transition(st->ldr_rt.Get(), D3D12_RESOURCE_STATE_COPY_SOURCE, D3D12_RESOURCE_STATE_COMMON);
        st->cmd_list->ResourceBarrier(1u, &end_bar);
    }

    st->cmd_list->Close();
    ID3D12CommandList* lists[] = {st->cmd_list.Get()};
    st->queue->ExecuteCommandLists(1u, lists);
    st->wait_gpu();

    const auto t1 = std::chrono::steady_clock::now();
    stats.cpu_ms = std::chrono::duration<float, std::milli>(t1 - t0).count();
    stats.gpu_ms = stats.cpu_ms;
    return stats;
}

Status D3d12RhiBackend::readback_rgba8(std::vector<uint8_t>& out_rgba8, uint32_t& out_w, uint32_t& out_h) {
    if (!initialized_ || !native_state_) {
        return std::unexpected(make_error(ErrorCode::InvalidArgument, "D3d12RhiBackend not initialized"));
    }
    auto* st = static_cast<D3d12NativeState*>(native_state_);
    st->wait_gpu();
    out_w = st->target_w;
    out_h = st->target_h;
    const size_t tight_row = static_cast<size_t>(out_w) * 4u;
    out_rgba8.resize(tight_row * out_h);

    D3D12_RANGE range{0u, static_cast<SIZE_T>(st->readback_total_bytes)};
    uint8_t* mapped = nullptr;
    if (FAILED(st->readback_buf->Map(0u, &range, reinterpret_cast<void**>(&mapped))) || !mapped) {
        return std::unexpected(make_error(ErrorCode::Internal, "Failed mapping D3D12 readback buffer"));
    }
    for (uint32_t y = 0u; y < out_h; ++y) {
        std::memcpy(out_rgba8.data() + y * tight_row,
                    mapped + static_cast<size_t>(y) * static_cast<size_t>(st->readback_row_pitch),
                    tight_row);
    }
    D3D12_RANGE empty_written{0u, 0u};
    st->readback_buf->Unmap(0u, &empty_written);
    return {};
}

Status D3d12RhiBackend::dump_ppm(const std::filesystem::path& out_path) {
    std::vector<uint8_t> rgba;
    uint32_t w = 0u, h = 0u;
    if (auto st = readback_rgba8(rgba, w, h); !st) return st;
    return write_rgba8_ppm(out_path, rgba, w, h);
}

RhiBackendInfo probe_d3d12_backend() {
    RhiBackendInfo info{};
    info.kind = RhiBackendKind::Direct3D12;
    info.name = "d3d12";
    info.compiled_in = true;
    info.runtime_available = false;
    info.caps.backend = RhiBackendKind::Direct3D12;
    info.caps.api_version = "Direct3D 12.0 (SM 6.0)";
    info.caps.hardware_accelerated = false;

    Microsoft::WRL::ComPtr<IDXGIFactory6> factory;
    if (FAILED(CreateDXGIFactory2(0, IID_PPV_ARGS(&factory)))) {
        info.detail = "CreateDXGIFactory2 failed during D3D12 runtime probe";
        return info;
    }

    Microsoft::WRL::ComPtr<IDXGIAdapter1> adapter;
    if (FAILED(factory->EnumAdapterByGpuPreference(
            0, DXGI_GPU_PREFERENCE_HIGH_PERFORMANCE, IID_PPV_ARGS(&adapter)))) {
        info.detail = "No DXGI graphics adapter detected";
        return info;
    }

    if (FAILED(D3D12CreateDevice(adapter.Get(), D3D_FEATURE_LEVEL_12_0, __uuidof(ID3D12Device), nullptr))) {
        info.detail = "DXGI adapter does not support Direct3D 12.0";
        return info;
    }

    DXGI_ADAPTER_DESC1 desc{};
    if (SUCCEEDED(adapter->GetDesc1(&desc))) {
        const bool is_software = (desc.Flags & DXGI_ADAPTER_FLAG_SOFTWARE) != 0u;
        info.caps.hardware_accelerated = !is_software;
        info.caps.dedicated_vram_bytes = static_cast<uint64_t>(desc.DedicatedVideoMemory);
        std::string name;
        for (wchar_t wc : desc.Description) {
            if (wc == L'\0') break;
            name.push_back((wc >= 0x20 && wc < 0x7F) ? static_cast<char>(wc) : '?');
        }
        info.caps.device_name = name.empty() ? std::string("Direct3D 12 Adapter") : std::move(name);
    } else {
        info.caps.hardware_accelerated = true;
        info.caps.device_name = "Direct3D 12 Adapter";
    }
    info.runtime_available = true;
    info.detail = "Direct3D 12.0 (SM 6.0) adapter verified via DXGI/D3D12 probe";
    return info;
}

#else

D3d12RhiBackend::~D3d12RhiBackend() {
    shutdown();
}

Status D3d12RhiBackend::init(const RhiDeviceConfig& config) {
    (void)config;
    caps_.backend = RhiBackendKind::Direct3D12;
    caps_.device_name = "Direct3D 12 (Unavailable on this host OS)";
    caps_.api_version = "Direct3D 12.0 / SM 6.0";
    return std::unexpected(make_error(
        ErrorCode::Unsupported,
        "Direct3D 12 backend requires Windows with -DSTRATUM_ENABLE_D3D12=ON"));
}

void D3d12RhiBackend::shutdown() noexcept {
    native_state_ = nullptr;
    initialized_ = false;
}

Status D3d12RhiBackend::resize(uint32_t, uint32_t) {
    return std::unexpected(make_error(ErrorCode::Unsupported, "Direct3D 12 backend is not active"));
}

Result<RhiFrameStats> D3d12RhiBackend::render_world(const ecs::World&, const assets::AssetRegistry&) {
    return std::unexpected(make_error(ErrorCode::Unsupported, "Direct3D 12 backend is not active"));
}

Status D3d12RhiBackend::readback_rgba8(std::vector<uint8_t>&, uint32_t&, uint32_t&) {
    return std::unexpected(make_error(ErrorCode::Unsupported, "Direct3D 12 backend is not active"));
}

Status D3d12RhiBackend::dump_ppm(const std::filesystem::path&) {
    return std::unexpected(make_error(ErrorCode::Unsupported, "Direct3D 12 backend is not active"));
}

RhiBackendInfo probe_d3d12_backend() {
    RhiBackendInfo info{};
    info.kind = RhiBackendKind::Direct3D12;
    info.name = "d3d12";
    info.compiled_in = false;
    info.runtime_available = false;
    info.detail = "Direct3D 12 backend available on Windows (-DSTRATUM_ENABLE_D3D12=ON); pure-CPU translation helpers active";
    info.caps.backend = RhiBackendKind::Direct3D12;
    info.caps.device_name = "Direct3D 12 (Windows target)";
    info.caps.api_version = "Direct3D 12.0 (SM 6.0)";
    return info;
}

#endif

} // namespace stratum::rhi
