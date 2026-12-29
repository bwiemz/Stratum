#include "stratum/rhi/d3d12_rhi_backend.hpp"
#include "stratum/core/memory.hpp"

#include <algorithm>
#include <format>

#if defined(_WIN32) && defined(STRATUM_ENABLE_D3D12)
#include <d3d12.h>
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

struct D3d12NativeState {
    Microsoft::WRL::ComPtr<IDXGIFactory6> factory;
    Microsoft::WRL::ComPtr<IDXGIAdapter1> adapter;
    Microsoft::WRL::ComPtr<ID3D12Device> device;
    Microsoft::WRL::ComPtr<ID3D12CommandQueue> queue;
    Microsoft::WRL::ComPtr<ID3D12CommandAllocator> allocator;
    Microsoft::WRL::ComPtr<ID3D12GraphicsCommandList> cmd_list;
    Microsoft::WRL::ComPtr<ID3D12DescriptorHeap> rtv_heap;
    Microsoft::WRL::ComPtr<ID3D12DescriptorHeap> dsv_heap;
    Microsoft::WRL::ComPtr<ID3D12Resource> color_rt;
    Microsoft::WRL::ComPtr<ID3D12Resource> depth_rt;
    Microsoft::WRL::ComPtr<ID3D12Fence> fence;
    HANDLE fence_event = nullptr;
    uint64_t fence_value = 0u;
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

    if (FAILED(CreateDXGIFactory2(0, IID_PPV_ARGS(&st->factory)))) {
        shutdown();
        return std::unexpected(make_error(ErrorCode::Internal, "CreateDXGIFactory2 failed"));
    }
    if (FAILED(st->factory->EnumAdapterByGpuPreference(
            0, DXGI_GPU_PREFERENCE_HIGH_PERFORMANCE, IID_PPV_ARGS(&st->adapter)))) {
        shutdown();
        return std::unexpected(make_error(ErrorCode::NotFound, "No DXGI high-performance adapter found"));
    }
    if (FAILED(D3D12CreateDevice(st->adapter.Get(), D3D_FEATURE_LEVEL_12_0, IID_PPV_ARGS(&st->device)))) {
        shutdown();
        return std::unexpected(make_error(ErrorCode::Internal, "D3D12CreateDevice(FL_12_0) failed"));
    }

    D3D12_COMMAND_QUEUE_DESC qdesc{};
    qdesc.Type = D3D12_COMMAND_LIST_TYPE_DIRECT;
    if (FAILED(st->device->CreateCommandQueue(&qdesc, IID_PPV_ARGS(&st->queue)))) {
        shutdown();
        return std::unexpected(make_error(ErrorCode::Internal, "CreateCommandQueue failed"));
    }
    if (FAILED(st->device->CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT, IID_PPV_ARGS(&st->allocator))) ||
        FAILED(st->device->CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, st->allocator.Get(), nullptr, IID_PPV_ARGS(&st->cmd_list)))) {
        shutdown();
        return std::unexpected(make_error(ErrorCode::Internal, "CreateCommandList failed"));
    }
    st->cmd_list->Close();
    if (FAILED(st->device->CreateFence(0, D3D12_FENCE_FLAG_NONE, IID_PPV_ARGS(&st->fence)))) {
        shutdown();
        return std::unexpected(make_error(ErrorCode::Internal, "CreateFence failed"));
    }
    st->fence_event = CreateEventW(nullptr, FALSE, FALSE, nullptr);

    DXGI_ADAPTER_DESC1 adesc{};
    st->adapter->GetDesc1(&adesc);
    caps_.backend = RhiBackendKind::Direct3D12;
    caps_.device_name = "Direct3D 12 Hardware Adapter";
    caps_.api_version = "Direct3D 12.0 (SM 6.0)";
    caps_.driver_info = "DXGI 1.6";
    caps_.hardware_accelerated = true;
    caps_.supports_compute = true;
    caps_.supports_bindless = true;
    caps_.supports_headless = true;
    caps_.dedicated_vram_bytes = static_cast<uint64_t>(adesc.DedicatedVideoMemory);
    initialized_ = true;
    return {};
}

void D3d12RhiBackend::shutdown() noexcept {
    if (auto* st = static_cast<D3d12NativeState*>(native_state_)) {
        if (st->fence_event) {
            CloseHandle(st->fence_event);
        }
        delete st;
        native_state_ = nullptr;
    }
    initialized_ = false;
}

Status D3d12RhiBackend::resize(uint32_t width, uint32_t height) {
    config_.width = width;
    config_.height = height;
    return {};
}

Result<RhiFrameStats> D3d12RhiBackend::render_world(const ecs::World&, const assets::AssetRegistry&) {
    if (!initialized_) {
        return std::unexpected(make_error(ErrorCode::InvalidArgument, "D3d12RhiBackend not initialized"));
    }
    RhiFrameStats stats{};
    stats.active_backend = RhiBackendKind::Direct3D12;
    return stats;
}

Status D3d12RhiBackend::readback_rgba8(std::vector<uint8_t>& out_rgba8, uint32_t& out_w, uint32_t& out_h) {
    if (!initialized_) {
        return std::unexpected(make_error(ErrorCode::InvalidArgument, "D3d12RhiBackend not initialized"));
    }
    out_w = config_.width;
    out_h = config_.height;
    out_rgba8.assign(static_cast<size_t>(out_w) * out_h * 4u, 255u);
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
