#include "stratum/rhi/rhi_device.hpp"
#include "stratum/assets/texture.hpp"
#include "stratum/ecs/components.hpp"
#include "stratum/rhi/d3d12_rhi_backend.hpp"
#include "stratum/rhi/metal_rhi_backend.hpp"
#include "stratum/rhi/software_rhi_backend.hpp"
#include "stratum/rhi/wgpu_rhi_backend.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <format>
#include <fstream>
#include <mutex>

namespace stratum::rhi {

namespace {

bool eq_icase(std::string_view a, std::string_view b) noexcept {
    if (a.size() != b.size()) {
        return false;
    }
    for (size_t i = 0; i < a.size(); ++i) {
        unsigned char ca = static_cast<unsigned char>(a[i]);
        unsigned char cb = static_cast<unsigned char>(b[i]);
        if (ca >= 'A' && ca <= 'Z') ca = static_cast<unsigned char>(ca + ('a' - 'A'));
        if (cb >= 'A' && cb <= 'Z') cb = static_cast<unsigned char>(cb + ('a' - 'A'));
        if (ca != cb) {
            return false;
        }
    }
    return true;
}

struct BackendRegistryEntry {
    RhiDeviceFactoryFn factory = nullptr;
    RhiBackendProbeFn probe = nullptr;
};

struct BackendRegistryState {
    std::mutex mutex;
    std::array<BackendRegistryEntry, 7> entries{};
    bool builtins_initialized = false;
};

BackendRegistryState& registry_state() {
    static BackendRegistryState s_state;
    return s_state;
}

std::unique_ptr<IRhiDevice> create_software_device() {
    return std::make_unique<SoftwareRhiBackend>();
}

RhiBackendInfo probe_software_device() {
    RhiBackendInfo info{};
    info.kind = RhiBackendKind::Software;
    info.name = "software";
    info.compiled_in = true;
    info.runtime_available = true;
    info.detail = "Pure-CPU barycentric PBR software rasterizer (always available)";
    info.caps = SoftwareRhiBackend::static_capabilities();
    return info;
}

std::unique_ptr<IRhiDevice> create_d3d12_device() {
    return std::make_unique<D3d12RhiBackend>();
}

std::unique_ptr<IRhiDevice> create_metal_device() {
    return std::make_unique<MetalRhiBackend>();
}

std::unique_ptr<IRhiDevice> create_webgpu_device() {
    return std::make_unique<WgpuRhiBackend>();
}

RhiBackendInfo default_unavailable_probe(RhiBackendKind kind) {
    RhiBackendInfo info{};
    info.kind = kind;
    info.name = std::string(to_string(kind));
    info.compiled_in = false;
    info.runtime_available = false;
    info.caps.backend = kind;
    switch (kind) {
        case RhiBackendKind::Vulkan:
            info.detail = "Vulkan backend not linked in this CPU-only target";
            break;
        case RhiBackendKind::OpenGL:
            info.detail = "OpenGL backend not linked in this CPU-only target";
            break;
        case RhiBackendKind::Direct3D12:
            return probe_d3d12_backend();
        case RhiBackendKind::Metal:
            return probe_metal_backend();
        case RhiBackendKind::WebGPU:
            return probe_webgpu_backend();
        case RhiBackendKind::Software:
            return probe_software_device();
        case RhiBackendKind::Auto:
            info.detail = "Automatic backend selection";
            break;
    }
    return info;
}

void ensure_builtins_locked(BackendRegistryState& st) noexcept {
    if (st.builtins_initialized) {
        return;
    }
    st.builtins_initialized = true;
    const size_t sw_idx = static_cast<size_t>(RhiBackendKind::Software);
    if (!st.entries[sw_idx].factory) {
        st.entries[sw_idx].factory = &create_software_device;
    }
    if (!st.entries[sw_idx].probe) {
        st.entries[sw_idx].probe = &probe_software_device;
    }
    const size_t d3d_idx = static_cast<size_t>(RhiBackendKind::Direct3D12);
    if (!st.entries[d3d_idx].factory) {
        st.entries[d3d_idx].factory = &create_d3d12_device;
    }
    if (!st.entries[d3d_idx].probe) {
        st.entries[d3d_idx].probe = &probe_d3d12_backend;
    }
    const size_t mtl_idx = static_cast<size_t>(RhiBackendKind::Metal);
    if (!st.entries[mtl_idx].factory) {
        st.entries[mtl_idx].factory = &create_metal_device;
    }
    if (!st.entries[mtl_idx].probe) {
        st.entries[mtl_idx].probe = &probe_metal_backend;
    }
    const size_t wgpu_idx = static_cast<size_t>(RhiBackendKind::WebGPU);
    if (!st.entries[wgpu_idx].factory) {
        st.entries[wgpu_idx].factory = &create_webgpu_device;
    }
    if (!st.entries[wgpu_idx].probe) {
        st.entries[wgpu_idx].probe = &probe_webgpu_backend;
    }
}

float srgb_channel(float c) noexcept {
    const float clamped = std::max(c, 0.0f);
    if (clamped <= 0.0031308f) {
        return clamped * 12.92f;
    }
    return 1.055f * std::pow(clamped, 1.0f / 2.4f) - 0.055f;
}

} // namespace

bool parse_rhi_backend(std::string_view text, RhiBackendKind& out) noexcept {
    if (eq_icase(text, "auto")) {
        out = RhiBackendKind::Auto;
        return true;
    }
    if (eq_icase(text, "vulkan") || eq_icase(text, "vk")) {
        out = RhiBackendKind::Vulkan;
        return true;
    }
    if (eq_icase(text, "opengl") || eq_icase(text, "gl") || eq_icase(text, "egl")) {
        out = RhiBackendKind::OpenGL;
        return true;
    }
    if (eq_icase(text, "d3d12") || eq_icase(text, "dx12") || eq_icase(text, "direct3d12")) {
        out = RhiBackendKind::Direct3D12;
        return true;
    }
    if (eq_icase(text, "metal") || eq_icase(text, "mtl")) {
        out = RhiBackendKind::Metal;
        return true;
    }
    if (eq_icase(text, "webgpu") || eq_icase(text, "wgpu")) {
        out = RhiBackendKind::WebGPU;
        return true;
    }
    if (eq_icase(text, "software") || eq_icase(text, "sw") || eq_icase(text, "cpu")) {
        out = RhiBackendKind::Software;
        return true;
    }
    return false;
}

Status IRhiDevice::dump_png(const std::filesystem::path& out_path) {
    std::vector<uint8_t> rgba;
    uint32_t w = 0u;
    uint32_t h = 0u;
    if (auto st = readback_rgba8(rgba, w, h); !st) {
        return st;
    }
    assets::TextureData tex{};
    tex.width = w;
    tex.height = h;
    tex.mip_levels = 1u;
    tex.srgb = true;
    tex.format = assets::TextureFormat::RGBA8;
    tex.rgba8 = std::move(rgba);
    return assets::save_png(out_path, tex);
}

void register_rhi_backend(RhiBackendKind kind,
                          RhiDeviceFactoryFn factory,
                          RhiBackendProbeFn probe) noexcept {
    const size_t idx = static_cast<size_t>(kind);
    if (idx == 0u || idx >= 7u) {
        return;
    }
    auto& st = registry_state();
    std::lock_guard<std::mutex> lock(st.mutex);
    ensure_builtins_locked(st);
    st.entries[idx].factory = factory;
    st.entries[idx].probe = probe;
}

std::vector<RhiBackendInfo> enumerate_rhi_backends() {
    std::array<BackendRegistryEntry, 7> snapshot{};
    {
        auto& st = registry_state();
        std::lock_guard<std::mutex> lock(st.mutex);
        ensure_builtins_locked(st);
        snapshot = st.entries;
    }

    static constexpr std::array<RhiBackendKind, 6> kOrder = {
        RhiBackendKind::Vulkan,
        RhiBackendKind::OpenGL,
        RhiBackendKind::Direct3D12,
        RhiBackendKind::Metal,
        RhiBackendKind::WebGPU,
        RhiBackendKind::Software
    };

    std::vector<RhiBackendInfo> out;
    out.reserve(kOrder.size());
    for (RhiBackendKind kind : kOrder) {
        const size_t idx = static_cast<size_t>(kind);
        if (snapshot[idx].probe != nullptr) {
            out.push_back(snapshot[idx].probe());
        } else {
            out.push_back(default_unavailable_probe(kind));
        }
    }
    return out;
}

RhiBackendKind resolve_rhi_backend_from(
    RhiBackendKind requested,
    std::span<const RhiBackendInfo> backends) noexcept {
    if (requested != RhiBackendKind::Auto) {
        return requested;
    }

    auto is_avail = [&](RhiBackendKind k) noexcept {
        for (const auto& b : backends) {
            if (b.kind == k && b.compiled_in && b.runtime_available) {
                return true;
            }
        }
        return false;
    };

    const platform::PlatformTarget target = platform::current_platform_target();
    if (target == platform::PlatformTarget::MacOS || target == platform::PlatformTarget::iOS) {
        if (is_avail(RhiBackendKind::Metal)) return RhiBackendKind::Metal;
        if (is_avail(RhiBackendKind::Vulkan)) return RhiBackendKind::Vulkan;
        if (is_avail(RhiBackendKind::OpenGL)) return RhiBackendKind::OpenGL;
        return RhiBackendKind::Software;
    }
    if (target == platform::PlatformTarget::Windows) {
        if (is_avail(RhiBackendKind::Vulkan)) return RhiBackendKind::Vulkan;
        if (is_avail(RhiBackendKind::Direct3D12)) return RhiBackendKind::Direct3D12;
        if (is_avail(RhiBackendKind::OpenGL)) return RhiBackendKind::OpenGL;
        return RhiBackendKind::Software;
    }
    if (target == platform::PlatformTarget::WebAssembly) {
        if (is_avail(RhiBackendKind::WebGPU)) return RhiBackendKind::WebGPU;
        return RhiBackendKind::Software;
    }
    // Linux / Android: Vulkan primary -> OpenGL -> Software
    if (is_avail(RhiBackendKind::Vulkan)) return RhiBackendKind::Vulkan;
    if (is_avail(RhiBackendKind::OpenGL)) return RhiBackendKind::OpenGL;
    return RhiBackendKind::Software;
}

RhiBackendKind resolve_rhi_backend(RhiBackendKind requested) noexcept {
    if (requested != RhiBackendKind::Auto) {
        return requested;
    }
    const std::vector<RhiBackendInfo> backends = enumerate_rhi_backends();
    return resolve_rhi_backend_from(requested, backends);
}

Result<std::unique_ptr<IRhiDevice>> create_rhi_device(RhiBackendKind requested) {
    const RhiBackendKind resolved = resolve_rhi_backend(requested);
    const size_t idx = static_cast<size_t>(resolved);
    if (idx == 0u || idx >= 7u) {
        return std::unexpected(make_error(ErrorCode::InvalidArgument, "Invalid RHI backend kind"));
    }

    RhiDeviceFactoryFn factory = nullptr;
    {
        auto& st = registry_state();
        std::lock_guard<std::mutex> lock(st.mutex);
        ensure_builtins_locked(st);
        factory = st.entries[idx].factory;
    }

    if (!factory) {
        return std::unexpected(make_error(
            ErrorCode::Unsupported,
            std::format("RHI backend '{}' is not available in this build", to_string(resolved))));
    }
    auto dev = factory();
    if (!dev) {
        return std::unexpected(make_error(
            ErrorCode::Internal,
            std::format("RHI backend '{}' factory returned null", to_string(resolved))));
    }
    return dev;
}

RhiSceneCameraAndLights extract_rhi_scene_camera_and_lights(
    const ecs::World& world,
    Float3 default_ambient) {
    RhiSceneCameraAndLights out{};
    out.ambient_color = default_ambient;
    out.sun_dir = normalize(Vec3(-0.4f, -1.0f, -0.3f));

    bool found_primary_cam = false;
    world.each<ecs::CameraComponent, ecs::TransformComponent>(
        [&](ecs::Entity, const ecs::CameraComponent& cc, const ecs::TransformComponent& tf) {
            if (!found_primary_cam || cc.primary) {
                const Mat4 wm = tf.dirty
                    ? Mat4::trs(Vec3(tf.position), tf.rotation, Vec3(1.0f))
                    : tf.world_matrix;
                out.cam_pos = wm.cols[3].xyz();
                out.cam_up = normalize(wm.cols[1].xyz());
                out.cam_fwd = normalize(-wm.cols[2].xyz());
                out.fov_deg = cc.fov_y_deg;
                out.near_z = std::max(cc.near_z, 0.01f);
                out.far_z = std::max(cc.far_z, out.near_z + 1.0f);
                found_primary_cam = true;
            }
        });

    bool found_sun = false;
    world.each<ecs::DirectionalLightComponent>(
        [&](ecs::Entity, const ecs::DirectionalLightComponent& lc) {
            if (!found_sun) {
                Vec3 d = normalize(Vec3(lc.direction));
                if (length_sq(d) < 1e-6f) {
                    d = normalize(Vec3(-0.4f, -1.0f, -0.3f));
                }
                out.sun_dir = d;
                out.sun_color = lc.color;
                out.sun_intensity = lc.intensity;
                out.sun_cast_shadows = lc.cast_shadows;
                found_sun = true;
            }
        });

    bool found_env = false;
    world.each<ecs::EnvironmentComponent>(
        [&](ecs::Entity, const ecs::EnvironmentComponent& env) {
            if (!found_env) {
                out.fog_density = std::max(0.0f, env.fog_density);
                out.fog_height_falloff = std::max(0.001f, env.fog_height_falloff);
                out.fog_start = std::max(0.0f, env.fog_start);
                out.fog_color = env.fog_color;
                found_env = true;
            }
        });

    world.each<ecs::TransformComponent, ecs::PointLightComponent>(
        [&](ecs::Entity, const ecs::TransformComponent& tf, const ecs::PointLightComponent& pl) {
            if (out.point_lights.size() >= 16u || pl.intensity <= 0.0f || pl.range <= 0.0f) {
                return;
            }
            const Mat4 wm = tf.dirty
                ? Mat4::trs(Vec3(tf.position), tf.rotation, Vec3(1.0f))
                : tf.world_matrix;
            out.point_lights.push_back(RhiPointLight{
                .position = wm.cols[3].xyz().to_float3(),
                .color = pl.color,
                .intensity = pl.intensity,
                .range = pl.range
            });
        });

    world.each<ecs::TransformComponent, ecs::SpotLightComponent>(
        [&](ecs::Entity, const ecs::TransformComponent& tf, const ecs::SpotLightComponent& sl) {
            if (out.spot_lights.size() >= 8u || sl.intensity <= 0.0f || sl.range <= 0.0f) {
                return;
            }
            const Mat4 wm = tf.dirty
                ? Mat4::trs(Vec3(tf.position), tf.rotation, Vec3(1.0f))
                : tf.world_matrix;
            Vec3 d = normalize(Vec3(sl.direction));
            if (length_sq(d) < 1e-6f) {
                d = Vec3(0.0f, -1.0f, 0.0f);
            }
            const float inner_rad = radians(std::clamp(sl.inner_cone_deg, 1.0f, 89.0f));
            const float outer_rad = radians(std::clamp(std::max(sl.outer_cone_deg, sl.inner_cone_deg + 0.5f), 1.5f, 89.5f));
            out.spot_lights.push_back(RhiSpotLight{
                .position = wm.cols[3].xyz().to_float3(),
                .direction = d.to_float3(),
                .color = sl.color,
                .intensity = sl.intensity,
                .range = sl.range,
                .inner_cos = std::cos(inner_rad),
                .outer_cos = std::cos(outer_rad)
            });
        });

    // Fold AreaLightComponent into a soft point light approximation for secondary backends
    world.each<ecs::TransformComponent, ecs::AreaLightComponent>(
        [&](ecs::Entity, const ecs::TransformComponent& tf, const ecs::AreaLightComponent& al) {
            if (out.point_lights.size() >= 16u || al.intensity <= 0.0f || al.range <= 0.0f) {
                return;
            }
            const Mat4 wm = tf.dirty
                ? Mat4::trs(Vec3(tf.position), tf.rotation, Vec3(1.0f))
                : tf.world_matrix;
            out.point_lights.push_back(RhiPointLight{
                .position = wm.cols[3].xyz().to_float3(),
                .color = al.color,
                .intensity = al.intensity * 0.65f,
                .range = al.range
            });
        });

    return out;
}

Mat4 make_perspective_gl(float fov_y_rad, float aspect, float near_z, float far_z) noexcept {
    const float f = 1.0f / std::tan(fov_y_rad * 0.5f);
    const float nf = 1.0f / (near_z - far_z);
    return Mat4(
        Vec4(f / aspect, 0.0f, 0.0f, 0.0f),
        Vec4(0.0f, f, 0.0f, 0.0f),
        Vec4(0.0f, 0.0f, (far_z + near_z) * nf, -1.0f),
        Vec4(0.0f, 0.0f, (2.0f * far_z * near_z) * nf, 0.0f)
    );
}

Mat4 make_ortho_gl(float left, float right, float bottom, float top, float near_z, float far_z) noexcept {
    const float rl = 1.0f / (right - left);
    const float tb = 1.0f / (top - bottom);
    const float fn = 1.0f / (far_z - near_z);
    return Mat4(
        Vec4(2.0f * rl, 0.0f, 0.0f, 0.0f),
        Vec4(0.0f, 2.0f * tb, 0.0f, 0.0f),
        Vec4(0.0f, 0.0f, -2.0f * fn, 0.0f),
        Vec4(-(right + left) * rl, -(top + bottom) * tb, -(far_z + near_z) * fn, 1.0f)
    );
}

Float3 aces_filmic_tonemap(Float3 hdr) noexcept {
    constexpr float a = 2.51f;
    constexpr float b = 0.03f;
    constexpr float c = 2.43f;
    constexpr float d = 0.59f;
    constexpr float e = 0.14f;
    auto map_ch = [](float x) noexcept {
        const float v = std::max(x, 0.0f);
        return std::clamp((v * (a * v + b)) / (v * (c * v + d) + e), 0.0f, 1.0f);
    };
    return Float3{map_ch(hdr.x), map_ch(hdr.y), map_ch(hdr.z)};
}

Float3 linear_to_srgb(Float3 linear_rgb) noexcept {
    return Float3{
        std::clamp(srgb_channel(linear_rgb.x), 0.0f, 1.0f),
        std::clamp(srgb_channel(linear_rgb.y), 0.0f, 1.0f),
        std::clamp(srgb_channel(linear_rgb.z), 0.0f, 1.0f)
    };
}

Status write_rgba8_ppm(const std::filesystem::path& out_path,
                       std::span<const uint8_t> rgba8,
                       uint32_t width,
                       uint32_t height) {
    if (width == 0u || height == 0u) {
        return std::unexpected(make_error(ErrorCode::InvalidArgument, "PPM image dimensions must be non-zero"));
    }
    const size_t expected_bytes = static_cast<size_t>(width) * static_cast<size_t>(height) * 4u;
    if (rgba8.size() < expected_bytes) {
        return std::unexpected(make_error(ErrorCode::InvalidArgument, "RGBA8 buffer smaller than dimensions"));
    }

    if (out_path.has_parent_path()) {
        std::error_code ec;
        std::filesystem::create_directories(out_path.parent_path(), ec);
    }

    std::ofstream ofs(out_path, std::ios::binary | std::ios::trunc);
    if (!ofs.is_open()) {
        return std::unexpected(make_error(ErrorCode::IoError,
                                          "Failed to open PPM output path: " + out_path.string()));
    }

    const std::string header = std::format("P6\n{} {}\n255\n", width, height);
    ofs.write(header.data(), static_cast<std::streamsize>(header.size()));

    std::vector<uint8_t> rgb_row(static_cast<size_t>(width) * 3u);
    for (uint32_t y = 0; y < height; ++y) {
        const uint8_t* src = rgba8.data() + static_cast<size_t>(y) * static_cast<size_t>(width) * 4u;
        for (uint32_t x = 0; x < width; ++x) {
            rgb_row[static_cast<size_t>(x) * 3u + 0u] = src[static_cast<size_t>(x) * 4u + 0u];
            rgb_row[static_cast<size_t>(x) * 3u + 1u] = src[static_cast<size_t>(x) * 4u + 1u];
            rgb_row[static_cast<size_t>(x) * 3u + 2u] = src[static_cast<size_t>(x) * 4u + 2u];
        }
        ofs.write(reinterpret_cast<const char*>(rgb_row.data()),
                  static_cast<std::streamsize>(rgb_row.size()));
    }

    if (!ofs.good()) {
        return std::unexpected(make_error(ErrorCode::IoError, "Failed writing PPM pixels"));
    }
    return {};
}

} // namespace stratum::rhi
