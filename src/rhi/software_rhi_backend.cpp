#include "stratum/rhi/software_rhi_backend.hpp"
#include "stratum/rhi/shader_inspector.hpp"
#include "stratum/assets/mesh.hpp"
#include "stratum/assets/texture.hpp"
#include "stratum/assets/texture_compress.hpp"
#include "stratum/core/memory.hpp"
#include "stratum/ecs/components.hpp"
#include "stratum/terrain/foliage.hpp"
#include "stratum/terrain/terrain_data.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstring>
#include <unordered_set>

namespace stratum::rhi {

namespace {

constexpr float kSwPi = 3.14159265359f;

struct ClipVert {
    Vec4 clip{0.0f, 0.0f, 0.0f, 1.0f};
    Vec3 world_pos{0.0f, 0.0f, 0.0f};
    Vec3 world_normal{0.0f, 1.0f, 0.0f};
    Vec3 world_tangent{1.0f, 0.0f, 0.0f};
    Float2 uv{0.0f, 0.0f};
    Float3 vert_color{1.0f, 1.0f, 1.0f};
    float roughness_override = -1.0f;
    float metallic_override = -1.0f;
};

ClipVert lerp_clip_vert(const ClipVert& a, const ClipVert& b, float t) noexcept {
    ClipVert out{};
    out.clip = a.clip + (b.clip - a.clip) * t;
    out.world_pos = a.world_pos + (b.world_pos - a.world_pos) * t;
    out.world_normal = a.world_normal + (b.world_normal - a.world_normal) * t;
    out.world_tangent = a.world_tangent + (b.world_tangent - a.world_tangent) * t;
    out.uv = Float2{a.uv.x + (b.uv.x - a.uv.x) * t, a.uv.y + (b.uv.y - a.uv.y) * t};
    out.vert_color = Float3{
        a.vert_color.x + (b.vert_color.x - a.vert_color.x) * t,
        a.vert_color.y + (b.vert_color.y - a.vert_color.y) * t,
        a.vert_color.z + (b.vert_color.z - a.vert_color.z) * t
    };
    out.roughness_override = a.roughness_override;
    out.metallic_override = a.metallic_override;
    return out;
}

// Sutherland-Hodgman clip against near plane z >= 0 (Vulkan clip space) and w >= eps.
uint32_t clip_triangle_near(const ClipVert in_tri[3], ClipVert out_poly[6]) noexcept {
    constexpr float kMinW = 1e-4f;
    auto inside = [](const ClipVert& v) noexcept {
        return v.clip.w >= kMinW && v.clip.z >= 0.0f;
    };
    auto eval_dist = [](const ClipVert& v) noexcept {
        return v.clip.z;
    };

    ClipVert tmp[6];
    uint32_t tmp_cnt = 0u;
    for (uint32_t i = 0u; i < 3u; ++i) {
        const ClipVert& a = in_tri[i];
        const ClipVert& b = in_tri[(i + 1u) % 3u];
        const bool a_in = a.clip.w >= kMinW;
        const bool b_in = b.clip.w >= kMinW;
        if (a_in && b_in) {
            tmp[tmp_cnt++] = b;
        } else if (a_in && !b_in) {
            const float denom = a.clip.w - b.clip.w;
            const float t = (std::abs(denom) > 1e-6f) ? ((a.clip.w - kMinW) / denom) : 0.0f;
            tmp[tmp_cnt++] = lerp_clip_vert(a, b, std::clamp(t, 0.0f, 1.0f));
        } else if (!a_in && b_in) {
            const float denom = a.clip.w - b.clip.w;
            const float t = (std::abs(denom) > 1e-6f) ? ((a.clip.w - kMinW) / denom) : 0.0f;
            tmp[tmp_cnt++] = lerp_clip_vert(a, b, std::clamp(t, 0.0f, 1.0f));
            tmp[tmp_cnt++] = b;
        }
    }
    if (tmp_cnt < 3u) {
        return 0u;
    }

    uint32_t out_cnt = 0u;
    for (uint32_t i = 0u; i < tmp_cnt; ++i) {
        const ClipVert& a = tmp[i];
        const ClipVert& b = tmp[(i + 1u) % tmp_cnt];
        const bool a_in = inside(a);
        const bool b_in = inside(b);
        if (a_in && b_in) {
            out_poly[out_cnt++] = b;
        } else if (a_in && !b_in) {
            const float da = eval_dist(a);
            const float db = eval_dist(b);
            const float t = (std::abs(da - db) > 1e-6f) ? (da / (da - db)) : 0.0f;
            out_poly[out_cnt++] = lerp_clip_vert(a, b, std::clamp(t, 0.0f, 1.0f));
        } else if (!a_in && b_in) {
            const float da = eval_dist(a);
            const float db = eval_dist(b);
            const float t = (std::abs(da - db) > 1e-6f) ? (da / (da - db)) : 0.0f;
            out_poly[out_cnt++] = lerp_clip_vert(a, b, std::clamp(t, 0.0f, 1.0f));
            out_poly[out_cnt++] = b;
        }
        if (out_cnt >= 6u) break;
    }
    return out_cnt;
}

float srgb_to_linear_u8(uint8_t c) noexcept {
    const float f = static_cast<float>(c) * (1.0f / 255.0f);
    if (f <= 0.04045f) {
        return f / 12.92f;
    }
    return std::pow((f + 0.055f) / 1.055f, 2.4f);
}

float ggx_d(float ndoth, float roughness) noexcept {
    const float a = roughness * roughness;
    const float a2 = a * a;
    const float d = ndoth * ndoth * (a2 - 1.0f) + 1.0f;
    return a2 / std::max(kSwPi * d * d, 1e-5f);
}

float schlick_g1(float ndotx, float roughness) noexcept {
    const float r = roughness + 1.0f;
    const float k = (r * r) * 0.125f;
    return ndotx / std::max(ndotx * (1.0f - k) + k, 1e-5f);
}

Vec3 fresnel_schlick(float cos_theta, Vec3 f0) noexcept {
    const float one_m = std::clamp(1.0f - cos_theta, 0.0f, 1.0f);
    const float p2 = one_m * one_m;
    const float p5 = p2 * p2 * one_m;
    return f0 + (Vec3::one() - f0) * p5;
}

Vec3 shade_pbr_direct(Vec3 N, Vec3 V, Vec3 L, Vec3 albedo, float metallic, float roughness, Vec3 radiance) noexcept {
    const float ndotl = std::max(dot(N, L), 0.0f);
    if (ndotl <= 0.0f) {
        return Vec3::zero();
    }
    const float ndotv = std::max(dot(N, V), 1e-4f);
    const Vec3 H = normalize(V + L);
    const float ndoth = std::max(dot(N, H), 0.0f);
    const float hdotv = std::max(dot(H, V), 0.0f);

    const Vec3 f0 = lerp(Vec3(0.04f), albedo, metallic);
    const float ndf = ggx_d(ndoth, roughness);
    const float g = schlick_g1(ndotv, roughness) * schlick_g1(ndotl, roughness);
    const Vec3 f = fresnel_schlick(hdotv, f0);

    const Vec3 spec = (f * (ndf * g)) * (1.0f / std::max(4.0f * ndotv * ndotl, 0.001f));
    const Vec3 kd = (Vec3::one() - f) * (1.0f - metallic);
    return (kd * albedo * (1.0f / kSwPi) + spec) * radiance * ndotl;
}

void compute_normal_matrix_3x3(const Mat4& wm, float out_m[9]) noexcept {
    const float a00 = wm.cols[0].x, a01 = wm.cols[1].x, a02 = wm.cols[2].x;
    const float a10 = wm.cols[0].y, a11 = wm.cols[1].y, a12 = wm.cols[2].y;
    const float a20 = wm.cols[0].z, a21 = wm.cols[1].z, a22 = wm.cols[2].z;

    out_m[0] = a11 * a22 - a12 * a21;
    out_m[1] = a12 * a20 - a10 * a22;
    out_m[2] = a10 * a21 - a11 * a20;
    out_m[3] = a02 * a21 - a01 * a22;
    out_m[4] = a00 * a22 - a02 * a20;
    out_m[5] = a01 * a20 - a00 * a21;
    out_m[6] = a01 * a12 - a02 * a11;
    out_m[7] = a02 * a10 - a00 * a12;
    out_m[8] = a00 * a11 - a01 * a10;

    const float det = a00 * out_m[0] + a01 * out_m[1] + a02 * out_m[2];
    if (det < 0.0f) {
        for (int i = 0; i < 9; ++i) out_m[i] = -out_m[i];
    }
}

Vec3 apply_mat3_rows(const float m[9], Vec3 v) noexcept {
    return Vec3(
        m[0] * v.x + m[1] * v.y + m[2] * v.z,
        m[3] * v.x + m[4] * v.y + m[5] * v.z,
        m[6] * v.x + m[7] * v.y + m[8] * v.z
    );
}

void rasterize_shadow_triangle(const Vec4& c0, const Vec4& c1, const Vec4& c2,
                               float* shadow_buf, uint32_t sres) noexcept {
    if (c0.w <= 1e-4f || c1.w <= 1e-4f || c2.w <= 1e-4f) return;
    const float iw0 = 1.0f / c0.w;
    const float iw1 = 1.0f / c1.w;
    const float iw2 = 1.0f / c2.w;

    const float sf = static_cast<float>(sres);
    const float x0 = (c0.x * iw0 * 0.5f + 0.5f) * sf;
    const float y0 = (c0.y * iw0 * 0.5f + 0.5f) * sf;
    const float z0 = c0.z * iw0;

    const float x1 = (c1.x * iw1 * 0.5f + 0.5f) * sf;
    const float y1 = (c1.y * iw1 * 0.5f + 0.5f) * sf;
    const float z1 = c1.z * iw1;

    const float x2 = (c2.x * iw2 * 0.5f + 0.5f) * sf;
    const float y2 = (c2.y * iw2 * 0.5f + 0.5f) * sf;
    const float z2 = c2.z * iw2;

    const float area = (x1 - x0) * (y2 - y0) - (y1 - y0) * (x2 - x0);
    if (std::abs(area) < 1e-5f) return;
    const float inv_area = 1.0f / area;

    const int min_x = std::max(0, static_cast<int>(std::floor(std::min({x0, x1, x2}))));
    const int max_x = std::min(static_cast<int>(sres) - 1, static_cast<int>(std::ceil(std::max({x0, x1, x2}))));
    const int min_y = std::max(0, static_cast<int>(std::floor(std::min({y0, y1, y2}))));
    const int max_y = std::min(static_cast<int>(sres) - 1, static_cast<int>(std::ceil(std::max({y0, y1, y2}))));
    if (min_x > max_x || min_y > max_y) return;

    const bool neg_area = (area < 0.0f);
    for (int py = min_y; py <= max_y; ++py) {
        const float fy = static_cast<float>(py) + 0.5f;
        float* row = shadow_buf + static_cast<size_t>(py) * sres;
        for (int px = min_x; px <= max_x; ++px) {
            const float fx = static_cast<float>(px) + 0.5f;
            const float e0 = (x2 - x1) * (fy - y1) - (y2 - y1) * (fx - x1);
            const float e1 = (x0 - x2) * (fy - y2) - (y0 - y2) * (fx - x2);
            const float e2 = (x1 - x0) * (fy - y0) - (y1 - y0) * (fx - x0);
            if (neg_area ? (e0 <= 0.0f && e1 <= 0.0f && e2 <= 0.0f)
                         : (e0 >= 0.0f && e1 >= 0.0f && e2 >= 0.0f)) {
                const float w0 = e0 * inv_area;
                const float w1 = e1 * inv_area;
                const float w2 = 1.0f - w0 - w1;
                const float z = w0 * z0 + w1 * z1 + w2 * z2;
                if (z >= 0.0f && z <= 1.0f && z < row[px]) {
                    row[px] = z;
                }
            }
        }
    }
}

float sample_shadow_pcf(const float* shadow_buf, uint32_t sres,
                        const Mat4& light_vp, Vec3 world_pos, Vec3 N, Vec3 L, float base_bias) noexcept {
    const Vec4 lc = light_vp * Vec4(world_pos, 1.0f);
    if (lc.w <= 1e-4f) return 1.0f;
    const float inv_w = 1.0f / lc.w;
    const float u = lc.x * inv_w * 0.5f + 0.5f;
    const float v = lc.y * inv_w * 0.5f + 0.5f;
    const float cur_d = lc.z * inv_w;
    if (u < 0.0f || u > 1.0f || v < 0.0f || v > 1.0f || cur_d < 0.0f || cur_d > 1.0f) {
        return 1.0f;
    }

    const float ndotl = std::max(dot(N, L), 0.0f);
    const float res_scale = 512.0f / static_cast<float>(std::max(sres, 256u));
    const float bias = std::max(base_bias * (1.8f + 2.7f * res_scale) * (1.0f - ndotl),
                                base_bias * (0.9f + 1.3f * res_scale));
    const float sf = static_cast<float>(sres);
    const float cx = u * sf;
    const float cy = v * sf;

    static constexpr float kOff[4][2] = {{-0.5f, -0.5f}, {0.5f, -0.5f}, {-0.5f, 0.5f}, {0.5f, 0.5f}};
    float vis = 0.0f;
    for (int i = 0; i < 4; ++i) {
        const int sx = std::clamp(static_cast<int>(cx + kOff[i][0]), 0, static_cast<int>(sres) - 1);
        const int sy = std::clamp(static_cast<int>(cy + kOff[i][1]), 0, static_cast<int>(sres) - 1);
        const float d = shadow_buf[static_cast<size_t>(sy) * sres + static_cast<size_t>(sx)];
        vis += (cur_d - bias <= d) ? 1.0f : 0.0f;
    }
    return vis * 0.25f;
}

assets::MeshData sw_skin_mesh_lbs(const RhiSkinnedMeshOverlay& sm) {
    assets::MeshData md{};
    const size_t vcount = sm.rest_vertices.size();
    md.vertices.resize(vcount);
    md.indices.reserve(sm.indices.size());
    for (size_t t = 0u; t + 2u < sm.indices.size(); t += 3u) {
        const uint32_t i0 = sm.indices[t];
        const uint32_t i1 = sm.indices[t + 1u];
        const uint32_t i2 = sm.indices[t + 2u];
        if (i0 < vcount && i1 < vcount && i2 < vcount) {
            md.indices.push_back(i0);
            md.indices.push_back(i1);
            md.indices.push_back(i2);
        }
    }
    const size_t bone_count = sm.bone_matrices.size();
    for (size_t i = 0u; i < sm.rest_vertices.size(); ++i) {
        const RhiSkinnedVertex& sv = sm.rest_vertices[i];
        Vec3 sp(0.0f);
        Vec3 sn(0.0f);
        Vec3 st(0.0f);
        float wsum = 0.0f;
        const Vec4 p4(sv.pos[0], sv.pos[1], sv.pos[2], 1.0f);
        const Vec4 n4(sv.normal[0], sv.normal[1], sv.normal[2], 0.0f);
        const Vec4 t4(sv.tangent[0], sv.tangent[1], sv.tangent[2], 0.0f);
        for (int b = 0; b < 4; ++b) {
            const float bw = sv.weights[b];
            if (bw <= 0.0f) continue;
            const uint16_t j = sv.joints[b];
            if (j < bone_count) {
                const Mat4& bm = sm.bone_matrices[j];
                sp += (bm * p4).xyz() * bw;
                sn += (bm * n4).xyz() * bw;
                st += (bm * t4).xyz() * bw;
                wsum += bw;
            }
        }
        if (wsum <= 1e-4f) {
            sp = p4.xyz();
            sn = n4.xyz();
            st = t4.xyz();
        }
        const Vec3 nn = (length_sq(sn) > 1e-6f) ? normalize(sn) : Vec3(0.0f, 1.0f, 0.0f);
        const Vec3 nt = (length_sq(st) > 1e-6f) ? normalize(st) : Vec3(1.0f, 0.0f, 0.0f);
        md.vertices[i] = assets::pack_vertex(sp.to_float3(), nn.to_float3(), nt.to_float3(),
                                             Float2{sv.uv[0], sv.uv[1]});
    }
    assets::compute_mesh_bounds(md);
    return md;
}

float sw_smoothstep(float e0, float e1, float x) noexcept {
    const float t = std::clamp((x - e0) / std::max(e1 - e0, 1e-6f), 0.0f, 1.0f);
    return t * t * (3.0f - 2.0f * t);
}

// Analytical Rayleigh + Mie sky dome + crisp solar disk matching GlRhiBackend
Float3 eval_analytical_sky(Vec3 rd, Vec3 sun_l, Vec3 sun_tint, float sun_scale) noexcept {
    const float elev = std::clamp(rd.y, 0.0f, 1.0f);
    const float sun_elev = std::clamp(sun_l.y, -0.2f, 1.0f);
    const Vec3 zenith_col = lerp(Vec3(0.06f, 0.14f, 0.34f), Vec3(0.11f, 0.32f, 0.78f),
                                 std::clamp(sun_elev * 1.6f + 0.25f, 0.0f, 1.0f));
    const Vec3 horizon_col = lerp(Vec3(0.86f, 0.44f, 0.24f), Vec3(0.58f, 0.76f, 0.96f),
                                  std::clamp(sun_elev * 1.8f + 0.15f, 0.0f, 1.0f));
    const float rayleigh_t = std::pow(1.0f - elev, 3.2f);
    Vec3 sky = lerp(zenith_col, horizon_col, rayleigh_t);

    const float cos_theta = std::clamp(dot(rd, sun_l), -1.0f, 1.0f);
    constexpr float g = 0.76f;
    constexpr float g2 = g * g;
    const float denom = std::max(1.0f + g2 - 2.0f * g * cos_theta, 0.02f);
    const float mie_phase = (1.0f - g2) / (4.0f * kSwPi * std::pow(denom, 1.5f));
    sky += sun_tint * (mie_phase * 0.18f * sun_scale);

    const float disk = sw_smoothstep(0.9991f, 0.99975f, cos_theta);
    sky += sun_tint * (disk * 14.0f * sun_scale) * sw_smoothstep(-0.02f, 0.03f, rd.y);

    if (rd.y < 0.0f) {
        const Vec3 ground = lerp(horizon_col * 0.45f, Vec3(0.07f, 0.08f, 0.10f),
                                 std::clamp(-rd.y * 4.0f, 0.0f, 1.0f));
        sky = lerp(sky, ground, sw_smoothstep(0.0f, -0.06f, rd.y));
    }
    return sky.to_float3();
}

float sample_r8_bilinear(std::span<const uint8_t> data, uint32_t w, uint32_t h, float u, float v) noexcept {
    const float fx = std::clamp(u, 0.0f, 1.0f) * static_cast<float>(w) - 0.5f;
    const float fy = std::clamp(v, 0.0f, 1.0f) * static_cast<float>(h) - 0.5f;
    const int x0 = std::clamp(static_cast<int>(std::floor(fx)), 0, static_cast<int>(w) - 1);
    const int y0 = std::clamp(static_cast<int>(std::floor(fy)), 0, static_cast<int>(h) - 1);
    const int x1 = std::min(static_cast<int>(w) - 1, x0 + 1);
    const int y1 = std::min(static_cast<int>(h) - 1, y0 + 1);
    const float tx = std::clamp(fx - static_cast<float>(x0), 0.0f, 1.0f);
    const float ty = std::clamp(fy - static_cast<float>(y0), 0.0f, 1.0f);
    const float c00 = static_cast<float>(data[static_cast<size_t>(y0) * w + static_cast<size_t>(x0)]) * (1.0f / 255.0f);
    const float c10 = static_cast<float>(data[static_cast<size_t>(y0) * w + static_cast<size_t>(x1)]) * (1.0f / 255.0f);
    const float c01 = static_cast<float>(data[static_cast<size_t>(y1) * w + static_cast<size_t>(x0)]) * (1.0f / 255.0f);
    const float c11 = static_cast<float>(data[static_cast<size_t>(y1) * w + static_cast<size_t>(x1)]) * (1.0f / 255.0f);
    const float top = c00 + (c10 - c00) * tx;
    const float bot = c01 + (c11 - c01) * tx;
    return top + (bot - top) * ty;
}

} // namespace

SoftwareRhiBackend::~SoftwareRhiBackend() {
    shutdown();
}

RhiCapabilities SoftwareRhiBackend::static_capabilities() {
    RhiCapabilities caps{};
    caps.backend = RhiBackendKind::Software;
    caps.device_name = "Stratum Software PBR Rasterizer (CPU)";
    caps.api_version = "Software 1.1 (C++23)";
    caps.driver_info = "Pure-CPU Zero-GPU Barycentric PBR + Normal/ORM/Skinned/Particles";
    caps.hardware_accelerated = false;
    caps.supports_compute = false;
    caps.supports_mesh_shaders = false;
    caps.supports_ray_tracing = false;
    caps.supports_bindless = false;
    caps.supports_headless = true;
    caps.supports_shadows = true;
    caps.supports_textures = true;
    caps.max_texture_dim = 4096u;
    caps.dedicated_vram_bytes = 0u;
    return caps;
}

Status SoftwareRhiBackend::allocate_buffers(uint32_t width, uint32_t height, uint32_t shadow_size) {
    free_buffers();

    const size_t pixels = static_cast<size_t>(width) * static_cast<size_t>(height);
    const size_t spixels = static_cast<size_t>(shadow_size) * static_cast<size_t>(shadow_size);

    hdr_bytes_ = pixels * sizeof(Float3);
    depth_bytes_ = pixels * sizeof(float);
    ldr_bytes_ = pixels * 4u;
    shadow_bytes_ = spixels * sizeof(float);

    hdr_buf_ = static_cast<Float3*>(tracked_alloc(hdr_bytes_, 16u, MemoryTag::Render));
    depth_buf_ = static_cast<float*>(tracked_alloc(depth_bytes_, 16u, MemoryTag::Render));
    ldr_rgba8_ = static_cast<uint8_t*>(tracked_alloc(ldr_bytes_, 16u, MemoryTag::Render));
    shadow_buf_ = static_cast<float*>(tracked_alloc(shadow_bytes_, 16u, MemoryTag::Render));

    if (!hdr_buf_ || !depth_buf_ || !ldr_rgba8_ || !shadow_buf_) {
        free_buffers();
        return std::unexpected(make_error(ErrorCode::OutOfMemory,
                                          "SoftwareRhiBackend failed to allocate framebuffers"));
    }

    shadow_size_ = shadow_size;
    tracked_bytes_ = static_cast<uint64_t>(hdr_bytes_ + depth_bytes_ + ldr_bytes_ + shadow_bytes_);
    return {};
}

void SoftwareRhiBackend::free_buffers() noexcept {
    if (hdr_buf_) {
        tracked_free(hdr_buf_, hdr_bytes_, MemoryTag::Render);
        hdr_buf_ = nullptr;
        hdr_bytes_ = 0u;
    }
    if (depth_buf_) {
        tracked_free(depth_buf_, depth_bytes_, MemoryTag::Render);
        depth_buf_ = nullptr;
        depth_bytes_ = 0u;
    }
    if (ldr_rgba8_) {
        tracked_free(ldr_rgba8_, ldr_bytes_, MemoryTag::Render);
        ldr_rgba8_ = nullptr;
        ldr_bytes_ = 0u;
    }
    if (shadow_buf_) {
        tracked_free(shadow_buf_, shadow_bytes_, MemoryTag::Render);
        shadow_buf_ = nullptr;
        shadow_bytes_ = 0u;
    }
    tracked_bytes_ = 0u;
}

Status SoftwareRhiBackend::init(const RhiDeviceConfig& config) {
    shutdown();
    if (config.width == 0u || config.height == 0u) {
        return std::unexpected(make_error(ErrorCode::InvalidArgument,
                                          "SoftwareRhiBackend dimensions must be non-zero"));
    }
    config_ = config;
    caps_ = static_capabilities();

    const uint32_t sres = std::clamp(config_.shadow_map_size, 256u, 1024u);
    if (auto st = allocate_buffers(config_.width, config_.height, sres); !st) {
        return st;
    }
    initialized_ = true;
    return {};
}

void SoftwareRhiBackend::shutdown() noexcept {
    free_buffers();
    texture_cache_.clear();
    terrain_cache_.clear();
    initialized_ = false;
}

bool SoftwareRhiBackend::invalidate_texture(uint64_t tex_asset_id) noexcept {
    return texture_cache_.erase(tex_asset_id) > 0u;
}

Status SoftwareRhiBackend::resize(uint32_t width, uint32_t height) {
    if (!initialized_) {
        return std::unexpected(make_error(ErrorCode::InvalidArgument, "SoftwareRhiBackend not initialized"));
    }
    if (width == 0u || height == 0u) {
        return std::unexpected(make_error(ErrorCode::InvalidArgument, "Invalid resize dimensions"));
    }
    if (width == config_.width && height == config_.height) {
        return {};
    }
    config_.width = width;
    config_.height = height;
    return allocate_buffers(width, height, shadow_size_);
}

const SoftwareRhiBackend::CachedTexture* SoftwareRhiBackend::resolve_texture(
    uint64_t tex_id,
    const assets::AssetRegistry& assets) {
    if (tex_id == 0u) return nullptr;
    if (auto it = texture_cache_.find(tex_id); it != texture_cache_.end()) {
        return &it->second;
    }
    const assets::TextureData* td = assets.get_texture(tex_id);
    if (!td || td->width == 0u || td->height == 0u || !td->has_pixel_payload()) {
        return nullptr;
    }

    CachedTexture ct{};
    ct.width = td->width;
    ct.height = td->height;
    ct.srgb = td->srgb;

    const size_t expected_bytes = static_cast<size_t>(td->width) * static_cast<size_t>(td->height) * 4u;
    if (!td->rgba8.empty()) {
        if (td->rgba8.size() < expected_bytes) {
            return nullptr;
        }
        ct.rgba8 = td->rgba8;
    } else if (td->is_block_compressed()) {
        auto dec = assets::decompress_texture_to_rgba8(*td, false);
        if (!dec || dec->rgba8.size() < expected_bytes) {
            return nullptr;
        }
        ct.rgba8 = std::move(dec->rgba8);
    } else {
        return nullptr;
    }

    auto [ins, ok] = texture_cache_.emplace(tex_id, std::move(ct));
    (void)ok;
    return &ins->second;
}

Result<RhiFrameStats> SoftwareRhiBackend::render_world(
    const ecs::World& world,
    const assets::AssetRegistry& assets) {
    if (!initialized_) {
        return std::unexpected(make_error(ErrorCode::InvalidArgument, "SoftwareRhiBackend not initialized"));
    }

    const auto t0 = std::chrono::steady_clock::now();

    const uint32_t w = config_.width;
    const uint32_t h = config_.height;
    const size_t total_px = static_cast<size_t>(w) * static_cast<size_t>(h);
    const RhiSceneCameraAndLights sc = extract_rhi_scene_camera_and_lights(world, config_.ambient_color);

    const float aspect = static_cast<float>(w) / static_cast<float>(h);
    const float fov_rad = radians(sc.fov_deg);
    const Vec3 cam_right = normalize(cross(sc.cam_fwd, sc.cam_up));
    const Vec3 cam_up_ortho = normalize(cross(cam_right, sc.cam_fwd));
    const Mat4 view = Mat4::look_at(sc.cam_pos, sc.cam_pos + sc.cam_fwd, sc.cam_up);
    const Mat4 proj = Mat4::perspective_vk(fov_rad, aspect, sc.near_z, sc.far_z);
    const Mat4 view_proj = proj * view;
    const Frustum cam_frustum = Frustum::from_view_proj(view_proj);

    // Shadow ortho frustum matching Vulkan's directional shadow framing
    const Vec3 sun_l = normalize(-sc.sun_dir);
    const Vec3 sun_up = (std::abs(sun_l.y) > 0.95f) ? Vec3(0.0f, 0.0f, 1.0f) : Vec3(0.0f, 1.0f, 0.0f);
    const float ext = std::min(config_.shadow_ortho_half_extent, 32.0f);
    const Vec3 focus(0.0f, 0.0f, 0.0f);
    const Mat4 light_view = Mat4::look_at(focus + sun_l * (ext * 1.4f), focus, sun_up);
    const Mat4 light_proj = Mat4::ortho_vk(-ext, ext, -ext, ext, 0.5f, ext * 3.2f);
    const Mat4 light_vp = light_proj * light_view;

    // 1. Clear depth, shadow depth, and sky background
    std::fill_n(depth_buf_, total_px, 1.0f);
    std::fill_n(shadow_buf_, static_cast<size_t>(shadow_size_) * shadow_size_, 1.0f);

    bool enable_atmo = config_.enable_atmosphere;
    float atmo_sun_scale = 1.0f;
    world.each<ecs::AtmosphereComponent>([&](ecs::Entity, const ecs::AtmosphereComponent& atmo) {
        if (atmo.enabled) {
            enable_atmo = true;
            atmo_sun_scale = std::clamp(atmo.sun_illuminance * 0.0625f, 0.25f, 2.5f);
        }
    });

    if (enable_atmo) {
        const float tan_half = std::tan(fov_rad * 0.5f);
        const Vec3 sun_tint(sc.sun_color);
        const float inv_w = 1.0f / static_cast<float>(std::max(1u, w));
        const float inv_h = 1.0f / static_cast<float>(std::max(1u, h));
        for (uint32_t y = 0u; y < h; ++y) {
            // y = 0 is top of screen (+1 NDC Y in world up)
            const float ndc_y = 1.0f - ((static_cast<float>(y) + 0.5f) * inv_h) * 2.0f;
            Float3* row = hdr_buf_ + static_cast<size_t>(y) * w;
            for (uint32_t x = 0u; x < w; ++x) {
                const float ndc_x = ((static_cast<float>(x) + 0.5f) * inv_w) * 2.0f - 1.0f;
                const Vec3 rd = normalize(sc.cam_fwd
                                          + cam_right * (ndc_x * tan_half * aspect)
                                          + cam_up_ortho * (ndc_y * tan_half));
                row[x] = eval_analytical_sky(rd, sun_l, sun_tint, atmo_sun_scale);
            }
        }
    } else {
        const Float3 sky_zenith = sc.fog_density > 0.0f
            ? Float3{sc.fog_color.x * 0.12f, sc.fog_color.y * 0.16f, sc.fog_color.z * 0.24f}
            : Float3{0.04f, 0.06f, 0.10f};
        const Float3 sky_horizon = sc.fog_density > 0.0f
            ? Float3{sc.fog_color.x * 0.32f, sc.fog_color.y * 0.38f, sc.fog_color.z * 0.48f}
            : Float3{0.04f, 0.06f, 0.10f};

        for (uint32_t y = 0u; y < h; ++y) {
            const float ty = static_cast<float>(y) / static_cast<float>(std::max(1u, h - 1u));
            const float blend = std::clamp(ty * 1.35f, 0.0f, 1.0f);
            const Float3 row_col{
                sky_zenith.x + (sky_horizon.x - sky_zenith.x) * blend,
                sky_zenith.y + (sky_horizon.y - sky_zenith.y) * blend,
                sky_zenith.z + (sky_horizon.z - sky_zenith.z) * blend
            };
            Float3* row = hdr_buf_ + static_cast<size_t>(y) * w;
            for (uint32_t x = 0u; x < w; ++x) {
                row[x] = row_col;
            }
        }
    }

    // Track entities overridden by explicit skinned meshes to avoid duplicate static draws
    std::unordered_set<uint64_t> skinned_override_entities;
    for (const auto& sm : skinned_meshes_) {
        if (sm.entity_packed_id != 0ULL && !sm.rest_vertices.empty() && !sm.indices.empty()) {
            skinned_override_entities.insert(sm.entity_packed_id);
        }
    }

    struct SwDrawItem {
        const assets::MeshData* mesh = nullptr;
        Mat4 model{Mat4::identity()};
        float normal_mat[9]{1, 0, 0, 0, 1, 0, 0, 0, 1};
        Float4 base_color{1.0f, 1.0f, 1.0f, 1.0f};
        Float3 emissive_color{0.0f, 0.0f, 0.0f};
        bool has_emissive_color = false;
        float metallic = 0.0f;
        float roughness = 0.5f;
        float emissive = 0.0f;
        uint8_t alpha_mode = 0u;
        float alpha_cutoff = 0.5f;
        bool cast_shadows = true;
        bool double_sided = false;
        const CachedTexture* albedo_tex = nullptr;
        const CachedTexture* normal_tex = nullptr;
        const CachedTexture* orm_tex = nullptr;
        const CachedTexture* emissive_tex = nullptr;
        float dist_sq = 0.0f;
    };

    auto populate_sw_material = [&](SwDrawItem& item, const ecs::MaterialComponent* mc) {
        if (!mc) return;
        item.base_color = mc->base_color;
        item.metallic = std::clamp(mc->metallic, 0.0f, 1.0f);
        item.roughness = std::clamp(mc->roughness, 0.045f, 1.0f);
        item.emissive = std::max(0.0f, mc->emissive);
        item.emissive_color = mc->emissive_color;
        item.has_emissive_color = (mc->emissive_color.x > 0.0f ||
                                   mc->emissive_color.y > 0.0f ||
                                   mc->emissive_color.z > 0.0f);
        item.alpha_mode = mc->alpha_mode;
        item.alpha_cutoff = std::clamp(mc->alpha_cutoff, 0.0f, 1.0f);
        item.albedo_tex = resolve_texture(mc->albedo_tex_id, assets);
        if (config_.enable_pbr_maps) {
            item.normal_tex = resolve_texture(mc->normal_tex_id, assets);
            item.orm_tex = resolve_texture(mc->orm_tex_id, assets);
            item.emissive_tex = resolve_texture(mc->emissive_tex_id, assets);
        }
    };

    std::vector<SwDrawItem> opaque_draws;
    std::vector<SwDrawItem> blend_draws;
    uint32_t total_instances = 0u;

    world.each<ecs::TransformComponent, ecs::MeshRendererComponent>(
        [&](ecs::Entity e, const ecs::TransformComponent& tf, const ecs::MeshRendererComponent& mr) {
            if (!mr.visible) return;
            if (skinned_override_entities.contains(e.packed())) return;
            const assets::MeshData* md = assets.get_mesh(mr.mesh_asset_id);
            if (!md || md->vertices.empty() || md->indices.empty()) return;
            ++total_instances;

            const Mat4 wm = tf.dirty
                ? Mat4::trs(Vec3(tf.position), tf.rotation, Vec3(tf.scale))
                : tf.world_matrix;

            SwDrawItem item{};
            item.mesh = md;
            item.model = wm;
            compute_normal_matrix_3x3(wm, item.normal_mat);
            item.cast_shadows = mr.cast_shadows;
            populate_sw_material(item, world.get<ecs::MaterialComponent>(e));
            const Vec3 diff = wm.cols[3].xyz() - sc.cam_pos;
            item.dist_sq = dot(diff, diff);

            if (item.alpha_mode == static_cast<uint8_t>(ecs::AlphaMode::Blend)) {
                blend_draws.push_back(item);
            } else {
                opaque_draws.push_back(item);
            }
        });

    // Deform explicit skinned-mesh overlays via CPU 4-bone LBS
    std::vector<assets::MeshData> deformed_skinned_meshes;
    deformed_skinned_meshes.reserve(skinned_meshes_.size());
    for (const RhiSkinnedMeshOverlay& sm : skinned_meshes_) {
        if (sm.rest_vertices.empty() || sm.indices.empty()) continue;
        deformed_skinned_meshes.push_back(sw_skin_mesh_lbs(sm));
    }
    size_t sm_mesh_idx = 0u;
    for (const RhiSkinnedMeshOverlay& sm : skinned_meshes_) {
        if (sm.rest_vertices.empty() || sm.indices.empty()) continue;
        const assets::MeshData* md = &deformed_skinned_meshes[sm_mesh_idx++];
        ++total_instances;
        SwDrawItem item{};
        item.mesh = md;
        item.model = Mat4::identity();
        item.cast_shadows = true;
        const ecs::Entity e{static_cast<uint32_t>(sm.entity_packed_id & 0xFFFFFFFFULL),
                            static_cast<uint32_t>(sm.entity_packed_id >> 32u)};
        if (sm.entity_packed_id != 0ULL && world.is_alive(e)) {
            if (const auto* tf = world.get<ecs::TransformComponent>(e)) {
                item.model = tf->dirty
                    ? Mat4::trs(Vec3(tf->position), tf->rotation, Vec3(tf->scale))
                    : tf->world_matrix;
            }
            if (const auto* mr = world.get<ecs::MeshRendererComponent>(e)) {
                item.cast_shadows = mr->cast_shadows;
            }
            populate_sw_material(item, world.get<ecs::MaterialComponent>(e));
        }
        compute_normal_matrix_3x3(item.model, item.normal_mat);
        const Vec3 diff = item.model.cols[3].xyz() - sc.cam_pos;
        item.dist_sq = dot(diff, diff);
        if (item.alpha_mode == static_cast<uint8_t>(ecs::AlphaMode::Blend)) {
            blend_draws.push_back(item);
        } else {
            opaque_draws.push_back(item);
        }
    }

    // Procedural / painted FoliageComponent instances
    world.each<ecs::TransformComponent, ecs::FoliageComponent>(
        [&](ecs::Entity, const ecs::TransformComponent&, const ecs::FoliageComponent& fc) {
            if (!fc.visible) return;
            auto fdata = terrain::foliage_data_from_component(fc);
            if (!fdata) return;
            for (const terrain::FoliageLayerInstances& layer : fdata->layers()) {
                if (!layer.desc.visible || layer.instances.empty()) continue;
                const assets::MeshData* md = assets.get_mesh(layer.desc.mesh_asset_id);
                if (!md || md->vertices.empty() || md->indices.empty()) continue;
                const CachedTexture* tex = resolve_texture(layer.desc.albedo_tex_id, assets);
                const float cull_d = std::max(1.0f, layer.desc.cull_distance_m * std::max(0.1f, fc.global_cull_scale));
                const float cull_d2 = cull_d * cull_d;
                for (const terrain::FoliageInstance& inst : layer.instances) {
                    const Vec3 diff = Vec3(inst.position) - sc.cam_pos;
                    const float d2 = dot(diff, diff);
                    if (d2 > cull_d2) continue;
                    const Mat4 wm = inst.model_matrix();
                    const Float4& bs = md->bounding_sphere;
                    const Vec3 center = wm.transform_point(Vec3(bs.x, bs.y, bs.z));
                    const float radius = bs.w * std::max(inst.scale, 1e-4f);
                    if (!cam_frustum.intersects_sphere(center, radius)) continue;

                    ++total_instances;
                    SwDrawItem item{};
                    item.mesh = md;
                    item.model = wm;
                    compute_normal_matrix_3x3(wm, item.normal_mat);
                    const float tr = static_cast<float>(inst.color_rgba8 & 0xFFu) * (1.0f / 255.0f);
                    const float tg = static_cast<float>((inst.color_rgba8 >> 8u) & 0xFFu) * (1.0f / 255.0f);
                    const float tb = static_cast<float>((inst.color_rgba8 >> 16u) & 0xFFu) * (1.0f / 255.0f);
                    item.base_color = Float4{
                        layer.desc.albedo.x * tr,
                        layer.desc.albedo.y * tg,
                        layer.desc.albedo.z * tb,
                        layer.desc.albedo.w
                    };
                    item.metallic = std::clamp(layer.desc.metallic, 0.0f, 1.0f);
                    item.roughness = std::clamp(layer.desc.roughness, 0.045f, 1.0f);
                    item.alpha_mode = (layer.desc.alpha_cutoff > 0.0f && tex != nullptr)
                        ? static_cast<uint8_t>(ecs::AlphaMode::Mask)
                        : static_cast<uint8_t>(ecs::AlphaMode::Opaque);
                    item.alpha_cutoff = std::clamp(layer.desc.alpha_cutoff, 0.0f, 1.0f);
                    item.cast_shadows = fc.cast_shadows && layer.desc.cast_shadows;
                    item.double_sided = layer.desc.double_sided;
                    item.albedo_tex = tex;
                    item.dist_sq = d2;
                    opaque_draws.push_back(item);
                }
            }
        });

    std::sort(blend_draws.begin(), blend_draws.end(),
              [](const SwDrawItem& a, const SwDrawItem& b) { return a.dist_sq > b.dist_sq; });

    RhiFrameStats stats{};
    stats.total_instances = total_instances;
    stats.active_backend = RhiBackendKind::Software;

    // 2. Shadow map pass
    std::vector<Vec4> shadow_verts;
    if (sc.sun_cast_shadows) {
        const float inv_shadow_xy = 1.0f / std::max(ext, 1e-3f);
        for (const SwDrawItem& item : opaque_draws) {
            if (!item.cast_shadows) continue;
            const Float4& bs = item.mesh->bounding_sphere;
            const Vec3 wc = item.model.transform_point(Vec3(bs.x, bs.y, bs.z));
            const float sx = length(item.model.cols[0].xyz());
            const float sy = length(item.model.cols[1].xyz());
            const float sz = length(item.model.cols[2].xyz());
            const float wr = bs.w * std::max({sx, sy, sz, 1e-4f});
            const Vec4 lc = light_vp * Vec4(wc, 1.0f);
            const float pad_xy = wr * inv_shadow_xy + 0.05f;
            if (lc.x + pad_xy < -1.0f || lc.x - pad_xy > 1.0f ||
                lc.y + pad_xy < -1.0f || lc.y - pad_xy > 1.0f) {
                continue;
            }

            const Mat4 mvp = light_vp * item.model;
            const auto& verts = item.mesh->vertices;
            const auto& idxs = item.mesh->indices;
            shadow_verts.resize(verts.size());
            for (size_t vi = 0u; vi < verts.size(); ++vi) {
                const auto& v = verts[vi];
                shadow_verts[vi] = mvp * Vec4(v.pos[0], v.pos[1], v.pos[2], 1.0f);
            }
            for (size_t i = 0u; i + 2u < idxs.size(); i += 3u) {
                const Vec4& c0 = shadow_verts[idxs[i + 0u]];
                const Vec4& c1 = shadow_verts[idxs[i + 1u]];
                const Vec4& c2 = shadow_verts[idxs[i + 2u]];
                rasterize_shadow_triangle(c0, c1, c2, shadow_buf_, shadow_size_);
            }
            ++stats.shadow_draws;
        }
    }

    const Vec3 sun_rad = Vec3(sc.sun_color) * sc.sun_intensity;
    const Vec3 amb_ground = Vec3(sc.ambient_color) * 0.45f;
    const Vec3 amb_sky = Vec3(sc.ambient_color) * 1.45f;

    auto sample_tex_rgba_raw = [](const CachedTexture* t, float u, float v, uint8_t out_rgba[4]) noexcept {
        if (!t || t->width == 0u || t->height == 0u ||
            t->rgba8.size() < static_cast<size_t>(t->width) * static_cast<size_t>(t->height) * 4u) {
            out_rgba[0] = 255u; out_rgba[1] = 255u; out_rgba[2] = 255u; out_rgba[3] = 255u;
            return;
        }
        const float su = std::isfinite(u) ? u : 0.0f;
        const float sv = std::isfinite(v) ? v : 0.0f;
        const float fu = std::clamp(su - std::floor(su), 0.0f, 1.0f);
        const float fv = std::clamp(sv - std::floor(sv), 0.0f, 1.0f);
        const uint32_t tx = std::min(t->width - 1u, static_cast<uint32_t>(fu * static_cast<float>(t->width)));
        const uint32_t ty = std::min(t->height - 1u, static_cast<uint32_t>(fv * static_cast<float>(t->height)));
        const uint8_t* p = t->rgba8.data() + (static_cast<size_t>(ty) * t->width + tx) * 4u;
        out_rgba[0] = p[0]; out_rgba[1] = p[1]; out_rgba[2] = p[2]; out_rgba[3] = p[3];
    };

    auto rasterize_clipped_tri = [&](const ClipVert& a, const ClipVert& b, const ClipVert& c,
                                     const Float4& base_col, float metallic, float roughness,
                                     float emissive, const Float3& emissive_color, bool has_emissive_color,
                                     uint8_t alpha_mode, float alpha_cutoff,
                                     const CachedTexture* albedo_tex,
                                     const CachedTexture* normal_tex,
                                     const CachedTexture* orm_tex,
                                     const CachedTexture* emissive_tex,
                                     bool double_sided, bool write_depth) {
        const float iw0 = 1.0f / a.clip.w;
        const float iw1 = 1.0f / b.clip.w;
        const float iw2 = 1.0f / c.clip.w;

        const float wf = static_cast<float>(w);
        const float hf = static_cast<float>(h);

        const float x0 = (a.clip.x * iw0 * 0.5f + 0.5f) * wf;
        const float y0 = (a.clip.y * iw0 * 0.5f + 0.5f) * hf;
        const float z0 = a.clip.z * iw0;

        const float x1 = (b.clip.x * iw1 * 0.5f + 0.5f) * wf;
        const float y1 = (b.clip.y * iw1 * 0.5f + 0.5f) * hf;
        const float z1 = b.clip.z * iw1;

        const float x2 = (c.clip.x * iw2 * 0.5f + 0.5f) * wf;
        const float y2 = (c.clip.y * iw2 * 0.5f + 0.5f) * hf;
        const float z2 = c.clip.z * iw2;

        const float area = (x1 - x0) * (y2 - y0) - (y1 - y0) * (x2 - x0);
        if (!double_sided && area >= 0.0f) return;
        if (std::abs(area) < 1e-4f) return;
        const float inv_area = 1.0f / area;
        const bool neg_area = (area < 0.0f);

        const int min_x = std::max(0, static_cast<int>(std::floor(std::min({x0, x1, x2}))));
        const int max_x = std::min(static_cast<int>(w) - 1, static_cast<int>(std::ceil(std::max({x0, x1, x2}))));
        const int min_y = std::max(0, static_cast<int>(std::floor(std::min({y0, y1, y2}))));
        const int max_y = std::min(static_cast<int>(h) - 1, static_cast<int>(std::ceil(std::max({y0, y1, y2}))));
        if (min_x > max_x || min_y > max_y) return;

        const Vec3 wp0 = a.world_pos * iw0;
        const Vec3 wp1 = b.world_pos * iw1;
        const Vec3 wp2 = c.world_pos * iw2;
        const Vec3 wn0 = a.world_normal * iw0;
        const Vec3 wn1 = b.world_normal * iw1;
        const Vec3 wn2 = c.world_normal * iw2;
        const Vec3 wt0 = a.world_tangent * iw0;
        const Vec3 wt1 = b.world_tangent * iw1;
        const Vec3 wt2 = c.world_tangent * iw2;
        const float u0 = a.uv.x * iw0, v0 = a.uv.y * iw0;
        const float u1 = b.uv.x * iw1, v1 = b.uv.y * iw1;
        const float u2 = c.uv.x * iw2, v2 = c.uv.y * iw2;
        const Vec3 vc0 = Vec3(a.vert_color) * iw0;
        const Vec3 vc1 = Vec3(b.vert_color) * iw1;
        const Vec3 vc2 = Vec3(c.vert_color) * iw2;
        const bool use_vert_pbr = (a.roughness_override >= 0.0f);
        const bool any_tex = (albedo_tex || normal_tex || orm_tex || emissive_tex);

        for (int py = min_y; py <= max_y; ++py) {
            const float fy = static_cast<float>(py) + 0.5f;
            float* drow = depth_buf_ + static_cast<size_t>(py) * w;
            Float3* hrow = hdr_buf_ + static_cast<size_t>(py) * w;

            for (int px = min_x; px <= max_x; ++px) {
                const float fx = static_cast<float>(px) + 0.5f;
                const float e0 = (x2 - x1) * (fy - y1) - (y2 - y1) * (fx - x1);
                const float e1 = (x0 - x2) * (fy - y2) - (y0 - y2) * (fx - x2);
                const float e2 = (x1 - x0) * (fy - y0) - (y1 - y0) * (fx - x0);
                if (neg_area ? !(e0 <= 0.0f && e1 <= 0.0f && e2 <= 0.0f)
                             : !(e0 >= 0.0f && e1 >= 0.0f && e2 >= 0.0f)) {
                    continue;
                }

                const float b0 = e0 * inv_area;
                const float b1 = e1 * inv_area;
                const float b2 = 1.0f - b0 - b1;
                const float depth = b0 * z0 + b1 * z1 + b2 * z2;
                if (depth < 0.0f || depth > 1.0f || depth > drow[px]) {
                    continue;
                }

                const float inv_w_interp = b0 * iw0 + b1 * iw1 + b2 * iw2;
                if (inv_w_interp <= 1e-8f) continue;
                const float w_corr = 1.0f / inv_w_interp;

                float uv_u = 0.0f;
                float uv_v = 0.0f;
                if (any_tex) {
                    uv_u = (u0 * b0 + u1 * b1 + u2 * b2) * w_corr;
                    uv_v = (v0 * b0 + v1 * b1 + v2 * b2) * w_corr;
                }

                float alpha = base_col.w;
                Vec3 albedo = Vec3(base_col.x, base_col.y, base_col.z) * ((vc0 * b0 + vc1 * b1 + vc2 * b2) * w_corr);

                if (albedo_tex && albedo_tex->width > 0u && albedo_tex->height > 0u) {
                    uint8_t p[4]{};
                    sample_tex_rgba_raw(albedo_tex, uv_u, uv_v, p);
                    alpha *= static_cast<float>(p[3]) * (1.0f / 255.0f);
                    if (albedo_tex->srgb) {
                        albedo *= Vec3(srgb_to_linear_u8(p[0]), srgb_to_linear_u8(p[1]), srgb_to_linear_u8(p[2]));
                    } else {
                        albedo *= Vec3(static_cast<float>(p[0]) / 255.0f,
                                       static_cast<float>(p[1]) / 255.0f,
                                       static_cast<float>(p[2]) / 255.0f);
                    }
                }

                if (alpha_mode == static_cast<uint8_t>(ecs::AlphaMode::Mask) && alpha < alpha_cutoff) {
                    continue;
                }

                const Vec3 wpos = (wp0 * b0 + wp1 * b1 + wp2 * b2) * w_corr;
                Vec3 N = normalize((wn0 * b0 + wn1 * b1 + wn2 * b2) * w_corr);
                if (length_sq(N) < 1e-6f) N = Vec3(0.0f, 1.0f, 0.0f);
                const Vec3 V = normalize(sc.cam_pos - wpos);
                if (double_sided && dot(N, V) < 0.0f) {
                    N = -N;
                }

                if (normal_tex && normal_tex->width > 0u && normal_tex->height > 0u) {
                    Vec3 T = (wt0 * b0 + wt1 * b1 + wt2 * b2) * w_corr;
                    T = T - N * dot(N, T);
                    const float tlen = length(T);
                    if (tlen > 1e-4f) {
                        T = T * (1.0f / tlen);
                    } else {
                        const Vec3 up_v = (std::abs(N.y) < 0.99f) ? Vec3(0.0f, 1.0f, 0.0f) : Vec3(1.0f, 0.0f, 0.0f);
                        T = normalize(cross(up_v, N));
                    }
                    const Vec3 B = cross(N, T);
                    uint8_t np[4]{};
                    sample_tex_rgba_raw(normal_tex, uv_u, uv_v, np);
                    const float nx = static_cast<float>(np[0]) * (2.0f / 255.0f) - 1.0f;
                    const float ny = static_cast<float>(np[1]) * (2.0f / 255.0f) - 1.0f;
                    const float nz_raw = static_cast<float>(np[2]) * (1.0f / 255.0f);
                    const float nz = (nz_raw <= 0.001f)
                        ? std::sqrt(std::max(0.0f, 1.0f - (nx * nx + ny * ny)))
                        : (nz_raw * 2.0f - 1.0f);
                    N = normalize(T * nx + B * ny + N * nz);
                }

                float mat_rough = use_vert_pbr ? a.roughness_override : roughness;
                float mat_metal = use_vert_pbr ? a.metallic_override : metallic;
                float ao = 1.0f;
                if (orm_tex && orm_tex->width > 0u && orm_tex->height > 0u) {
                    uint8_t op[4]{};
                    sample_tex_rgba_raw(orm_tex, uv_u, uv_v, op);
                    ao = std::clamp(static_cast<float>(op[0]) * (1.0f / 255.0f), 0.0f, 1.0f);
                    const float orm_g = static_cast<float>(op[1]) * (1.0f / 255.0f);
                    const float orm_b = static_cast<float>(op[2]) * (1.0f / 255.0f);
                    mat_rough = std::clamp(mat_rough * orm_g, 0.045f, 1.0f);
                    mat_metal = std::clamp(std::max(mat_metal, orm_b), 0.0f, 1.0f);
                }

                if (debug_view_mode_ != DebugViewMode::Lit) {
                    Vec3 dbg = N * 0.5f + Vec3(0.5f);
                    if (debug_view_mode_ == DebugViewMode::Roughness) {
                        dbg = Vec3(mat_rough);
                    } else if (debug_view_mode_ == DebugViewMode::Metallic) {
                        dbg = lerp(Vec3(0.06f, 0.09f, 0.16f), Vec3(1.0f, 0.92f, 0.58f), mat_metal);
                    } else if (debug_view_mode_ == DebugViewMode::Albedo) {
                        dbg = Vec3(
                            std::pow(std::clamp(albedo.x, 0.0f, 1.0f), 1.0f / 2.2f),
                            std::pow(std::clamp(albedo.y, 0.0f, 1.0f), 1.0f / 2.2f),
                            std::pow(std::clamp(albedo.z, 0.0f, 1.0f), 1.0f / 2.2f));
                    } else if (debug_view_mode_ == DebugViewMode::Depth) {
                        const float vz = std::max(length(sc.cam_pos - wpos), 0.1f);
                        const float d = std::clamp(1.0f - std::log2(vz / 0.1f) / std::log2(200.0f / 0.1f), 0.0f, 1.0f);
                        dbg = Vec3(d);
                    } else if (debug_view_mode_ == DebugViewMode::ShaderComplexity) {
                        const float heat = std::clamp(0.24f + 0.12f * (mat_metal > 0.01f ? 1.0f : 0.0f) +
                                                      0.10f * (mat_rough < 0.35f ? 1.0f : 0.0f) +
                                                      0.06f * (normal_tex ? 1.0f : 0.0f) +
                                                      0.05f * (orm_tex ? 1.0f : 0.0f), 0.0f, 1.0f);
                        const float shade = 0.85f + 0.15f * std::max(dot(N, sun_l), 0.0f);
                        dbg = Vec3(eval_shader_complexity_heatmap(heat)) * shade;
                    } else if (debug_view_mode_ == DebugViewMode::ReactiveMask) {
                        const float rv = std::clamp(
                            std::max(!write_depth ? 0.88f : 0.0f, (mat_rough < 0.22f ? 0.38f : 0.0f)),
                            0.0f, 1.0f);
                        dbg = lerp(Vec3(0.05f, 0.12f, 0.32f), Vec3(0.98f, 0.28f, 0.10f), rv);
                    }
                    if (write_depth) {
                        drow[px] = depth;
                        hrow[px] = dbg.to_float3();
                    } else {
                        const float a_clamped = std::clamp(alpha, 0.0f, 1.0f);
                        const Vec3 dst(hrow[px]);
                        hrow[px] = (dst * (1.0f - a_clamped) + dbg * a_clamped).to_float3();
                    }
                    continue;
                }

                const float shadow = sc.sun_cast_shadows
                    ? sample_shadow_pcf(shadow_buf_, shadow_size_, light_vp, wpos, N, sun_l, config_.shadow_bias)
                    : 1.0f;

                Vec3 color = shade_pbr_direct(N, V, sun_l, albedo, mat_metal, mat_rough, sun_rad) * shadow;

                for (const RhiPointLight& pl : sc.point_lights) {
                    const Vec3 to_l = Vec3(pl.position) - wpos;
                    const float d2 = dot(to_l, to_l);
                    const float r2 = pl.range * pl.range;
                    if (d2 >= r2 || d2 < 1e-6f) continue;
                    const float dist = std::sqrt(d2);
                    const float ratio = d2 / r2;
                    const float win = std::max(0.0f, 1.0f - ratio * ratio);
                    const float atten = (win * win) / (d2 + 1.0f);
                    color += shade_pbr_direct(N, V, to_l * (1.0f / dist), albedo, mat_metal, mat_rough,
                                              Vec3(pl.color) * (pl.intensity * atten));
                }

                for (const RhiSpotLight& sl : sc.spot_lights) {
                    const Vec3 to_l = Vec3(sl.position) - wpos;
                    const float d2 = dot(to_l, to_l);
                    const float r2 = sl.range * sl.range;
                    if (d2 >= r2 || d2 < 1e-6f) continue;
                    const float dist = std::sqrt(d2);
                    const Vec3 L = to_l * (1.0f / dist);
                    const float cos_a = dot(-L, Vec3(sl.direction));
                    if (cos_a <= sl.outer_cos) continue;
                    const float cone = std::clamp((cos_a - sl.outer_cos) / std::max(sl.inner_cos - sl.outer_cos, 1e-4f), 0.0f, 1.0f);
                    const float ratio = d2 / r2;
                    const float win = std::max(0.0f, 1.0f - ratio * ratio);
                    const float atten = (win * win * cone * cone) / (d2 + 1.0f);
                    color += shade_pbr_direct(N, V, L, albedo, mat_metal, mat_rough,
                                              Vec3(sl.color) * (sl.intensity * atten));
                }

                const float hemi = 0.5f * N.y + 0.5f;
                const Vec3 amb = lerp(amb_ground, amb_sky, hemi) * albedo * (1.0f - mat_metal * 0.5f) * ao;

                Vec3 emissive_term = Vec3::zero();
                if (emissive_tex && emissive_tex->width > 0u && emissive_tex->height > 0u) {
                    uint8_t ep[4]{};
                    sample_tex_rgba_raw(emissive_tex, uv_u, uv_v, ep);
                    const Vec3 e_rgb = emissive_tex->srgb
                        ? Vec3(srgb_to_linear_u8(ep[0]), srgb_to_linear_u8(ep[1]), srgb_to_linear_u8(ep[2]))
                        : Vec3(static_cast<float>(ep[0]) / 255.0f,
                               static_cast<float>(ep[1]) / 255.0f,
                               static_cast<float>(ep[2]) / 255.0f);
                    emissive_term = e_rgb * std::max(emissive, 1.0f) + albedo * emissive;
                } else if (has_emissive_color) {
                    emissive_term = Vec3(emissive_color) * emissive;
                } else {
                    emissive_term = albedo * emissive;
                }
                color += amb + emissive_term;

                if (sc.fog_density > 0.0f) {
                    const float cam_dist = length(wpos - sc.cam_pos);
                    const float fdist = std::max(0.0f, cam_dist - sc.fog_start);
                    const float hfactor = std::exp(-std::max(0.0f, wpos.y) * sc.fog_height_falloff);
                    const float fog_t = 1.0f - std::exp(-fdist * sc.fog_density * 0.45f * hfactor);
                    color = lerp(color, Vec3(sc.fog_color), std::clamp(fog_t, 0.0f, 0.85f));
                }

                if (write_depth) {
                    drow[px] = depth;
                    hrow[px] = color.to_float3();
                } else {
                    const float a_clamped = std::clamp(alpha, 0.0f, 1.0f);
                    const Vec3 dst(hrow[px]);
                    hrow[px] = (dst * (1.0f - a_clamped) + color * a_clamped).to_float3();
                }
            }
        }
    };

    std::vector<ClipVert> xform_verts;
    auto draw_mesh_item = [&](const SwDrawItem& item, bool write_depth) {
        const Float4& bs = item.mesh->bounding_sphere;
        const Vec3 center = item.model.transform_point(Vec3(bs.x, bs.y, bs.z));
        const float sx = length(item.model.cols[0].xyz());
        const float sy = length(item.model.cols[1].xyz());
        const float sz = length(item.model.cols[2].xyz());
        const float radius = bs.w * std::max({sx, sy, sz, 1e-4f});
        if (!cam_frustum.intersects_sphere(center, radius)) {
            return;
        }

        const auto& verts = item.mesh->vertices;
        const auto& idxs = item.mesh->indices;
        const bool double_sided = item.double_sided || !write_depth ||
                                  item.alpha_mode == static_cast<uint8_t>(ecs::AlphaMode::Mask);
        const bool need_uv = (item.albedo_tex != nullptr || item.normal_tex != nullptr ||
                              item.orm_tex != nullptr || item.emissive_tex != nullptr);
        const bool need_tangent = (item.normal_tex != nullptr);
        ++stats.visible_draws;

        xform_verts.resize(verts.size());
        for (size_t vi = 0u; vi < verts.size(); ++vi) {
            const assets::PackedVertex& pv = verts[vi];
            ClipVert& cv = xform_verts[vi];
            const Vec3 wp = item.model.transform_point(Vec3(pv.pos[0], pv.pos[1], pv.pos[2]));
            const Float3 ln = assets::decode_oct_snorm16x2(pv.normal_oct);
            cv.clip = view_proj * Vec4(wp, 1.0f);
            cv.world_pos = wp;
            cv.world_normal = normalize(apply_mat3_rows(item.normal_mat, Vec3(ln)));
            if (need_tangent) {
                const Float3 lt = assets::decode_oct_snorm16x2(pv.tangent_oct);
                const Vec3 wt = item.model.cols[0].xyz() * lt.x
                              + item.model.cols[1].xyz() * lt.y
                              + item.model.cols[2].xyz() * lt.z;
                cv.world_tangent = (length_sq(wt) > 1e-6f) ? normalize(wt) : Vec3(1.0f, 0.0f, 0.0f);
            } else {
                cv.world_tangent = Vec3(1.0f, 0.0f, 0.0f);
            }
            cv.uv = need_uv ? Float2{assets::f16_to_float(pv.uv[0]), assets::f16_to_float(pv.uv[1])}
                            : Float2{0.0f, 0.0f};
            cv.vert_color = Float3{1.0f, 1.0f, 1.0f};
            cv.roughness_override = -1.0f;
            cv.metallic_override = -1.0f;
        }

        for (size_t i = 0u; i + 2u < idxs.size(); i += 3u) {
            const ClipVert& v0 = xform_verts[idxs[i + 0u]];
            const ClipVert& v1 = xform_verts[idxs[i + 1u]];
            const ClipVert& v2 = xform_verts[idxs[i + 2u]];

            if (v0.clip.w >= 1e-4f && v1.clip.w >= 1e-4f && v2.clip.w >= 1e-4f &&
                v0.clip.z >= 0.0f && v1.clip.z >= 0.0f && v2.clip.z >= 0.0f) {
                if ((v0.clip.x < -v0.clip.w && v1.clip.x < -v1.clip.w && v2.clip.x < -v2.clip.w) ||
                    (v0.clip.x >  v0.clip.w && v1.clip.x >  v1.clip.w && v2.clip.x >  v2.clip.w) ||
                    (v0.clip.y < -v0.clip.w && v1.clip.y < -v1.clip.w && v2.clip.y < -v2.clip.w) ||
                    (v0.clip.y >  v0.clip.w && v1.clip.y >  v1.clip.w && v2.clip.y >  v2.clip.w) ||
                    (v0.clip.z >  v0.clip.w && v1.clip.z >  v1.clip.w && v2.clip.z >  v2.clip.w)) {
                    continue;
                }
                rasterize_clipped_tri(v2, v0, v1,
                                      item.base_color, item.metallic, item.roughness,
                                      item.emissive, item.emissive_color, item.has_emissive_color,
                                      item.alpha_mode, item.alpha_cutoff,
                                      item.albedo_tex, item.normal_tex, item.orm_tex, item.emissive_tex,
                                      double_sided, write_depth);
                ++stats.triangles_rendered;
                continue;
            }

            ClipVert tri[3] = {v0, v1, v2};
            ClipVert poly[6]{};
            const uint32_t cnt = clip_triangle_near(tri, poly);
            for (uint32_t t = 1u; t + 1u < cnt; ++t) {
                rasterize_clipped_tri(poly[0], poly[t], poly[t + 1u],
                                      item.base_color, item.metallic, item.roughness,
                                      item.emissive, item.emissive_color, item.has_emissive_color,
                                      item.alpha_mode, item.alpha_cutoff,
                                      item.albedo_tex, item.normal_tex, item.orm_tex, item.emissive_tex,
                                      double_sided, write_depth);
                ++stats.triangles_rendered;
            }
        }
    };

    // 3. Render TerrainComponent landscapes
    world.each<ecs::TransformComponent, ecs::TerrainComponent>(
        [&](ecs::Entity e, const ecs::TransformComponent& tf, const ecs::TerrainComponent& tc) {
            if (!tc.visible) return;
            auto td = terrain::terrain_data_from_component(tc);
            if (!td || !td->is_valid()) return;

            auto& cached = terrain_cache_[e.packed()];
            if (cached.revision != td->revision() || cached.vertices.empty()) {
                cached.revision = td->revision();
                cached.vertices.clear();
                cached.indices.clear();

                const uint32_t tw = td->width();
                const uint32_t td_d = td->depth();
                const uint32_t step = std::max<uint32_t>(1u, std::max(tw, td_d) / 33u);
                const uint32_t gw = (tw - 1u) / step + 1u;
                const uint32_t gd = (td_d - 1u) / step + 1u;
                const auto& layers = td->layers();

                cached.vertices.reserve(static_cast<size_t>(gw) * gd);
                for (uint32_t gz = 0u; gz < gd; ++gz) {
                    const uint32_t iz = std::min(td_d - 1u, gz * step);
                    for (uint32_t gx = 0u; gx < gw; ++gx) {
                        const uint32_t ix = std::min(tw - 1u, gx * step);
                        const Vec3 p = td->vertex_local_pos(ix, iz);
                        const Vec3 n = td->vertex_normal(ix, iz);
                        const Float4 splat = td->splat_at(ix, iz);
                        const Float3 c{
                            layers[0].albedo.x * splat.x + layers[1].albedo.x * splat.y +
                                layers[2].albedo.x * splat.z + layers[3].albedo.x * splat.w,
                            layers[0].albedo.y * splat.x + layers[1].albedo.y * splat.y +
                                layers[2].albedo.y * splat.z + layers[3].albedo.y * splat.w,
                            layers[0].albedo.z * splat.x + layers[1].albedo.z * splat.y +
                                layers[2].albedo.z * splat.z + layers[3].albedo.z * splat.w
                        };
                        const float rough =
                            layers[0].roughness * splat.x + layers[1].roughness * splat.y +
                            layers[2].roughness * splat.z + layers[3].roughness * splat.w;
                        const float metal =
                            layers[0].metallic * splat.x + layers[1].metallic * splat.y +
                            layers[2].metallic * splat.z + layers[3].metallic * splat.w;
                        cached.vertices.push_back(CachedTerrainVertex{
                            p.to_float3(), n.to_float3(), c, std::clamp(rough, 0.08f, 1.0f), std::clamp(metal, 0.0f, 1.0f)
                        });
                    }
                }
                cached.indices.reserve(static_cast<size_t>(gw - 1u) * (gd - 1u) * 6u);
                for (uint32_t gz = 0u; gz + 1u < gd; ++gz) {
                    for (uint32_t gx = 0u; gx + 1u < gw; ++gx) {
                        const uint32_t i00 = gz * gw + gx;
                        const uint32_t i10 = gz * gw + (gx + 1u);
                        const uint32_t i01 = (gz + 1u) * gw + gx;
                        const uint32_t i11 = (gz + 1u) * gw + (gx + 1u);
                        cached.indices.push_back(i00);
                        cached.indices.push_back(i01);
                        cached.indices.push_back(i11);
                        cached.indices.push_back(i00);
                        cached.indices.push_back(i11);
                        cached.indices.push_back(i10);
                    }
                }
            }

            const Vec3 offset(tf.position);
            ++stats.visible_draws;
            for (size_t i = 0u; i + 2u < cached.indices.size(); i += 3u) {
                ClipVert tri[3]{};
                for (int k = 0; k < 3; ++k) {
                    const auto& tv = cached.vertices[cached.indices[i + static_cast<size_t>(k)]];
                    const Vec3 wp = Vec3(tv.pos) + offset;
                    tri[k].clip = view_proj * Vec4(wp, 1.0f);
                    tri[k].world_pos = wp;
                    tri[k].world_normal = Vec3(tv.normal);
                    tri[k].vert_color = tv.color;
                    tri[k].roughness_override = tv.roughness;
                    tri[k].metallic_override = tv.metallic;
                }
                ClipVert poly[6]{};
                const uint32_t cnt = clip_triangle_near(tri, poly);
                for (uint32_t t = 1u; t + 1u < cnt; ++t) {
                    rasterize_clipped_tri(poly[0], poly[t], poly[t + 1u],
                                          Float4{1.0f, 1.0f, 1.0f, 1.0f}, 0.0f, 0.85f,
                                          0.0f, Float3{0.0f, 0.0f, 0.0f}, false,
                                          0u, 0.5f, nullptr, nullptr, nullptr, nullptr, false, true);
                    ++stats.triangles_rendered;
                }
            }
        });

    // 4. Opaque & Alpha-Mask meshes (including deformed skinned meshes)
    for (const SwDrawItem& item : opaque_draws) {
        draw_mesh_item(item, true);
    }

    // 5. Sorted back-to-front Alpha-Blend meshes
    for (const SwDrawItem& item : blend_draws) {
        draw_mesh_item(item, false);
    }

    // 5b. Depth-tested camera-facing billboard particles (submitted via set_particles)
    std::vector<RhiParticleBillboard> all_particles;
    if (!particles_.empty()) {
        all_particles.assign(particles_.begin(), particles_.end());
    }

    if (!all_particles.empty() && debug_view_mode_ == DebugViewMode::Lit) {
        std::sort(all_particles.begin(), all_particles.end(),
                  [&](const RhiParticleBillboard& a, const RhiParticleBillboard& b) {
                      const Vec3 da = Vec3(a.position) - sc.cam_pos;
                      const Vec3 db = Vec3(b.position) - sc.cam_pos;
                      return dot(da, da) > dot(db, db);
                  });

        const float wf = static_cast<float>(w);
        const float hf = static_cast<float>(h);
        for (const RhiParticleBillboard& p : all_particles) {
            if (!std::isfinite(p.size) || p.size <= 0.0f ||
                !std::isfinite(p.position.x) || !std::isfinite(p.position.y) || !std::isfinite(p.position.z)) {
                continue;
            }
            const Vec4 cc = view_proj * Vec4(p.position.x, p.position.y, p.position.z, 1.0f);
            if (!std::isfinite(cc.w) || cc.w <= 1e-3f) continue;
            const float inv_w = 1.0f / cc.w;
            const float cz = cc.z * inv_w;
            if (!std::isfinite(cz) || cz < 0.0f || cz > 1.0f) continue;

            const float cx = (cc.x * inv_w * 0.5f + 0.5f) * wf;
            const float cy = (cc.y * inv_w * 0.5f + 0.5f) * hf;
            const Vec3 edge_world = Vec3(p.position) + cam_up_ortho * (p.size * 0.5f);
            const Vec4 ec = view_proj * Vec4(edge_world, 1.0f);
            const float half_px = (std::isfinite(ec.w) && ec.w > 1e-3f)
                ? std::max(1.0f, std::abs(((ec.y / ec.w) * 0.5f + 0.5f) * hf - cy))
                : std::max(1.0f, (p.size * 0.5f * hf) * inv_w);
            if (!std::isfinite(cx) || !std::isfinite(cy) || !std::isfinite(half_px) || half_px <= 0.5f) continue;

            const float clamped_min_x = std::clamp(std::floor(cx - half_px), 0.0f, wf);
            const float clamped_max_x = std::clamp(std::ceil(cx + half_px), -1.0f, wf - 1.0f);
            const float clamped_min_y = std::clamp(std::floor(cy - half_px), 0.0f, hf);
            const float clamped_max_y = std::clamp(std::ceil(cy + half_px), -1.0f, hf - 1.0f);
            const int min_x = static_cast<int>(clamped_min_x);
            const int max_x = static_cast<int>(clamped_max_x);
            const int min_y = static_cast<int>(clamped_min_y);
            const int max_y = static_cast<int>(clamped_max_y);
            if (min_x > max_x || min_y > max_y) continue;

            const CachedTexture* ptex = (p.texture_id != 0ULL) ? resolve_texture(p.texture_id, assets) : nullptr;
            const float inv_half = 1.0f / half_px;
            const float cs = std::cos(-p.rotation_rad);
            const float sn = std::sin(-p.rotation_rad);

            for (int py = min_y; py <= max_y; ++py) {
                const float dy = (static_cast<float>(py) + 0.5f - cy) * inv_half;
                const float* drow = depth_buf_ + static_cast<size_t>(py) * w;
                Float3* hrow = hdr_buf_ + static_cast<size_t>(py) * w;
                for (int px = min_x; px <= max_x; ++px) {
                    if (cz > drow[px]) continue;
                    const float dx = (static_cast<float>(px) + 0.5f - cx) * inv_half;
                    const float rx = dx * cs - dy * sn;
                    const float ry = dx * sn + dy * cs;
                    if (std::abs(rx) > 1.0f || std::abs(ry) > 1.0f) continue;

                    float pr = p.color.x;
                    float pg = p.color.y;
                    float pb = p.color.z;
                    float pa = p.color.w;
                    if (ptex && ptex->width > 0u && ptex->height > 0u) {
                        uint8_t tp[4]{};
                        sample_tex_rgba_raw(ptex, rx * 0.5f + 0.5f, ry * 0.5f + 0.5f, tp);
                        pa *= static_cast<float>(tp[3]) * (1.0f / 255.0f);
                        if (ptex->srgb) {
                            pr *= srgb_to_linear_u8(tp[0]);
                            pg *= srgb_to_linear_u8(tp[1]);
                            pb *= srgb_to_linear_u8(tp[2]);
                        } else {
                            pr *= static_cast<float>(tp[0]) * (1.0f / 255.0f);
                            pg *= static_cast<float>(tp[1]) * (1.0f / 255.0f);
                            pb *= static_cast<float>(tp[2]) * (1.0f / 255.0f);
                        }
                    } else {
                        const float r2 = rx * rx + ry * ry;
                        if (r2 > 1.0f) continue;
                        const float radial = (1.0f - r2) * (1.0f - r2);
                        const float boost = 0.75f + 1.25f * radial;
                        pr *= boost; pg *= boost; pb *= boost;
                        pa *= radial;
                    }
                    if (pa <= 0.002f) continue;
                    if (p.additive) {
                        hrow[px].x += pr * pa;
                        hrow[px].y += pg * pa;
                        hrow[px].z += pb * pa;
                    } else {
                        const float a = std::clamp(pa, 0.0f, 1.0f);
                        hrow[px].x = hrow[px].x * (1.0f - a) + pr * a;
                        hrow[px].y = hrow[px].y * (1.0f - a) + pg * a;
                        hrow[px].z = hrow[px].z * (1.0f - a) + pb * a;
                    }
                }
            }
            ++stats.visible_draws;
            stats.triangles_rendered += 2u;
        }
    }

    // 5c. Optional Software Half-Res Bright-Pass Bloom (off by default to preserve Rank 4 goldens)
    const float eff_bloom = (cinematic_post_.active && cinematic_post_.bloom_intensity >= 0.0f)
        ? cinematic_post_.bloom_intensity
        : (config_.enable_bloom ? (config_.bloom_intensity > 0.0f ? config_.bloom_intensity : 0.35f) : 0.0f);

    if (eff_bloom > 1e-4f && debug_view_mode_ == DebugViewMode::Lit) {
        const uint32_t bw = std::max(1u, w / 2u);
        const uint32_t bh = std::max(1u, h / 2u);
        std::vector<Float3> b0(static_cast<size_t>(bw) * bh, Float3{0.0f, 0.0f, 0.0f});
        std::vector<Float3> b1(static_cast<size_t>(bw) * bh, Float3{0.0f, 0.0f, 0.0f});

        // Bright-pass 2x2 box downsample
        for (uint32_t by = 0u; by < bh; ++by) {
            const uint32_t sy0 = std::min(h - 1u, by * 2u);
            const uint32_t sy1 = std::min(h - 1u, by * 2u + 1u);
            for (uint32_t bx = 0u; bx < bw; ++bx) {
                const uint32_t sx0 = std::min(w - 1u, bx * 2u);
                const uint32_t sx1 = std::min(w - 1u, bx * 2u + 1u);
                const Float3& c00 = hdr_buf_[static_cast<size_t>(sy0) * w + sx0];
                const Float3& c10 = hdr_buf_[static_cast<size_t>(sy0) * w + sx1];
                const Float3& c01 = hdr_buf_[static_cast<size_t>(sy1) * w + sx0];
                const Float3& c11 = hdr_buf_[static_cast<size_t>(sy1) * w + sx1];
                Float3 avg{
                    (c00.x + c10.x + c01.x + c11.x) * 0.25f,
                    (c00.y + c10.y + c01.y + c11.y) * 0.25f,
                    (c00.z + c10.z + c01.z + c11.z) * 0.25f
                };
                const float lum = std::max({avg.x, avg.y, avg.z});
                const float knee = 0.5f;
                float soft = std::clamp(lum - 1.0f + knee, 0.0f, 2.0f * knee);
                soft = (soft * soft) / (4.0f * knee);
                const float contrib = std::max(soft, lum - 1.0f) / std::max(lum, 1e-4f);
                const float s = std::max(contrib, 0.0f);
                b0[static_cast<size_t>(by) * bw + bx] = Float3{
                    std::min(avg.x * s, 32.0f),
                    std::min(avg.y * s, 32.0f),
                    std::min(avg.z * s, 32.0f)
                };
            }
        }

        // Two separable 5-tap Gaussian blur passes
        static constexpr float kW[5] = {0.0625f, 0.25f, 0.375f, 0.25f, 0.0625f};
        for (int pass = 0; pass < 2; ++pass) {
            const int stride_px = (pass == 0) ? 1 : 2;
            for (uint32_t by = 0u; by < bh; ++by) {
                for (uint32_t bx = 0u; bx < bw; ++bx) {
                    Float3 acc{0.0f, 0.0f, 0.0f};
                    for (int k = -2; k <= 2; ++k) {
                        const int sx = std::clamp(static_cast<int>(bx) + k * stride_px, 0, static_cast<int>(bw) - 1);
                        const Float3& c = b0[static_cast<size_t>(by) * bw + static_cast<size_t>(sx)];
                        const float kw = kW[k + 2];
                        acc.x += c.x * kw; acc.y += c.y * kw; acc.z += c.z * kw;
                    }
                    b1[static_cast<size_t>(by) * bw + bx] = acc;
                }
            }
            for (uint32_t by = 0u; by < bh; ++by) {
                for (uint32_t bx = 0u; bx < bw; ++bx) {
                    Float3 acc{0.0f, 0.0f, 0.0f};
                    for (int k = -2; k <= 2; ++k) {
                        const int sy = std::clamp(static_cast<int>(by) + k * stride_px, 0, static_cast<int>(bh) - 1);
                        const Float3& c = b1[static_cast<size_t>(sy) * bw + bx];
                        const float kw = kW[k + 2];
                        acc.x += c.x * kw; acc.y += c.y * kw; acc.z += c.z * kw;
                    }
                    b0[static_cast<size_t>(by) * bw + bx] = acc;
                }
            }
        }

        // Bilinear additive composite into HDR buffer
        const float sx_scale = static_cast<float>(bw) / static_cast<float>(w);
        const float sy_scale = static_cast<float>(bh) / static_cast<float>(h);
        for (uint32_t py = 0u; py < h; ++py) {
            const float fy = (static_cast<float>(py) + 0.5f) * sy_scale - 0.5f;
            const int y0 = std::clamp(static_cast<int>(std::floor(fy)), 0, static_cast<int>(bh) - 1);
            const int y1 = std::min(static_cast<int>(bh) - 1, y0 + 1);
            const float ty = std::clamp(fy - static_cast<float>(y0), 0.0f, 1.0f);
            Float3* hrow = hdr_buf_ + static_cast<size_t>(py) * w;
            for (uint32_t px = 0u; px < w; ++px) {
                const float fx = (static_cast<float>(px) + 0.5f) * sx_scale - 0.5f;
                const int x0 = std::clamp(static_cast<int>(std::floor(fx)), 0, static_cast<int>(bw) - 1);
                const int x1 = std::min(static_cast<int>(bw) - 1, x0 + 1);
                const float tx = std::clamp(fx - static_cast<float>(x0), 0.0f, 1.0f);
                const Float3& c00 = b0[static_cast<size_t>(y0) * bw + static_cast<size_t>(x0)];
                const Float3& c10 = b0[static_cast<size_t>(y0) * bw + static_cast<size_t>(x1)];
                const Float3& c01 = b0[static_cast<size_t>(y1) * bw + static_cast<size_t>(x0)];
                const Float3& c11 = b0[static_cast<size_t>(y1) * bw + static_cast<size_t>(x1)];
                const float bx_r = (c00.x + (c10.x - c00.x) * tx) * (1.0f - ty) + (c01.x + (c11.x - c01.x) * tx) * ty;
                const float bx_g = (c00.y + (c10.y - c00.y) * tx) * (1.0f - ty) + (c01.y + (c11.y - c01.y) * tx) * ty;
                const float bx_b = (c00.z + (c10.z - c00.z) * tx) * (1.0f - ty) + (c01.z + (c11.z - c01.z) * tx) * ty;
                hrow[px].x += bx_r * eff_bloom;
                hrow[px].y += bx_g * eff_bloom;
                hrow[px].z += bx_b * eff_bloom;
            }
        }
    }

    // 6. ACES Filmic tonemap + linear->sRGB -> RGBA8 (+ optional Rank 12 Cinematic PostFX)
    const float exposure = (cinematic_post_.active && cinematic_post_.exposure > 0.0f)
        ? std::max(cinematic_post_.exposure, 0.01f)
        : std::max(config_.exposure, 0.01f);
    const bool debug_bypass = (debug_view_mode_ != DebugViewMode::Lit);
    const bool sw_dof = !debug_bypass && cinematic_post_.has_dof();
    const float inv_w = 1.0f / static_cast<float>(std::max(1u, w));
    const float inv_h = 1.0f / static_cast<float>(std::max(1u, h));
    const float cur_aspect = static_cast<float>(w) / static_cast<float>(std::max(1u, h));
    const float near_z = std::max(sc.near_z, 0.01f);
    const float far_z = std::max(sc.far_z, near_z + 1.0f);

    auto linearize_ndc_depth = [&](float d) noexcept -> float {
        if (d >= 0.99999f) return far_z;
        const float denom = far_z - d * (far_z - near_z);
        return (denom > 1e-5f) ? ((near_z * far_z) / denom) : far_z;
    };

    for (uint32_t py = 0u; py < h; ++py) {
        const float uv_y = (static_cast<float>(py) + 0.5f) * inv_h;
        for (uint32_t px = 0u; px < w; ++px) {
            const size_t i = static_cast<size_t>(py) * static_cast<size_t>(w) + static_cast<size_t>(px);
            Float3 hdr = hdr_buf_[i];
            if (sw_dof) {
                const float dist = linearize_ndc_depth(depth_buf_[i]);
                const float dof_focus = std::max(cinematic_post_.dof_focus_dist, 0.1f);
                const float focal_m = std::clamp(cinematic_post_.dof_focal_length, 10.0f, 300.0f) * 0.001f;
                const float coc = std::clamp(
                    std::abs(dist - dof_focus) / std::max(dist, 0.1f) *
                    (focal_m * std::clamp(cinematic_post_.dof_aperture, 0.0f, 32.0f)) * 22.0f,
                    0.0f, 1.0f);
                if (coc > 0.02f) {
                    const int rad = std::max(1, static_cast<int>(std::round(coc * 5.0f * (static_cast<float>(h) / 360.0f))));
                    Float3 acc = hdr;
                    float wsum = 1.0f;
                    static constexpr int kDx[8] = {1, -1, 0, 0, 1, -1, 1, -1};
                    static constexpr int kDy[8] = {0, 0, 1, -1, 1, 1, -1, -1};
                    for (int k = 0; k < 8; ++k) {
                        const int sx = std::clamp(static_cast<int>(px) + kDx[k] * rad, 0, static_cast<int>(w) - 1);
                        const int sy = std::clamp(static_cast<int>(py) + kDy[k] * rad, 0, static_cast<int>(h) - 1);
                        const size_t si = static_cast<size_t>(sy) * static_cast<size_t>(w) + static_cast<size_t>(sx);
                        acc.x += hdr_buf_[si].x;
                        acc.y += hdr_buf_[si].y;
                        acc.z += hdr_buf_[si].z;
                        wsum += 1.0f;
                    }
                    const float blend = std::clamp((coc - 0.02f) / 0.25f, 0.0f, 1.0f);
                    hdr.x = hdr.x + (acc.x / wsum - hdr.x) * blend;
                    hdr.y = hdr.y + (acc.y / wsum - hdr.y) * blend;
                    hdr.z = hdr.z + (acc.z / wsum - hdr.z) * blend;
                }
            }

            Float3 out_col{};
            if (debug_bypass) {
                out_col = Float3{
                    std::clamp(hdr.x, 0.0f, 1.0f),
                    std::clamp(hdr.y, 0.0f, 1.0f),
                    std::clamp(hdr.z, 0.0f, 1.0f)
                };
            } else {
                const Float3 exposed{
                    hdr.x * exposure,
                    hdr.y * exposure,
                    hdr.z * exposure
                };
                out_col = linear_to_srgb(aces_filmic_tonemap(exposed));
                if (cinematic_post_.active) {
                    if (cinematic_post_.fade_rgba.w > 0.0f) {
                        const float fa = std::clamp(cinematic_post_.fade_rgba.w, 0.0f, 1.0f);
                        out_col.x = out_col.x + (std::clamp(cinematic_post_.fade_rgba.x, 0.0f, 1.0f) - out_col.x) * fa;
                        out_col.y = out_col.y + (std::clamp(cinematic_post_.fade_rgba.y, 0.0f, 1.0f) - out_col.y) * fa;
                        out_col.z = out_col.z + (std::clamp(cinematic_post_.fade_rgba.z, 0.0f, 1.0f) - out_col.z) * fa;
                    }
                    if (cinematic_post_.letterbox_aspect > 0.0f) {
                        const float uv_x = (static_cast<float>(px) + 0.5f) * inv_w;
                        if (cinematic_post_.letterbox_aspect > cur_aspect + 1e-4f) {
                            const float bar = 0.5f * (1.0f - cur_aspect / cinematic_post_.letterbox_aspect);
                            if (uv_y < bar || uv_y > 1.0f - bar) {
                                out_col = Float3{0.0f, 0.0f, 0.0f};
                            }
                        } else if (cinematic_post_.letterbox_aspect < cur_aspect - 1e-4f) {
                            const float bar = 0.5f * (1.0f - cinematic_post_.letterbox_aspect / cur_aspect);
                            if (uv_x < bar || uv_x > 1.0f - bar) {
                                out_col = Float3{0.0f, 0.0f, 0.0f};
                            }
                        }
                    }
                }
            }
            ldr_rgba8_[i * 4u + 0u] = static_cast<uint8_t>(std::clamp(out_col.x * 255.0f + 0.5f, 0.0f, 255.0f));
            ldr_rgba8_[i * 4u + 1u] = static_cast<uint8_t>(std::clamp(out_col.y * 255.0f + 0.5f, 0.0f, 255.0f));
            ldr_rgba8_[i * 4u + 2u] = static_cast<uint8_t>(std::clamp(out_col.z * 255.0f + 0.5f, 0.0f, 255.0f));
            ldr_rgba8_[i * 4u + 3u] = 255u;
        }
    }

    // 7. Full CPU UI overlay compositing (solid, textured, and bilinear derivative-AA SDF glyphs)
    if (ui_overlay_ != nullptr && !ui_overlay_->commands.empty() &&
        !ui_overlay_->vertices.empty() && !ui_overlay_->indices.empty()) {
        const auto& verts = ui_overlay_->vertices;
        const auto& idxs = ui_overlay_->indices;
        auto unpack_rgba = [](uint32_t c, float out[4]) noexcept {
            out[0] = static_cast<float>(c & 0xFFu) * (1.0f / 255.0f);
            out[1] = static_cast<float>((c >> 8u) & 0xFFu) * (1.0f / 255.0f);
            out[2] = static_cast<float>((c >> 16u) & 0xFFu) * (1.0f / 255.0f);
            out[3] = static_cast<float>((c >> 24u) & 0xFFu) * (1.0f / 255.0f);
        };
        auto is_top_left = [](float x0, float y0, float x1, float y1) noexcept {
            return (y0 < y1) || (y0 == y1 && x0 > x1);
        };

        for (const RhiUiDrawCmd& cmd : ui_overlay_->commands) {
            const int clip_x0 = std::max(0, static_cast<int>(std::floor(cmd.clip_x)));
            const int clip_y0 = std::max(0, static_cast<int>(std::floor(cmd.clip_y)));
            const int clip_x1 = std::min(static_cast<int>(w), static_cast<int>(std::ceil(cmd.clip_x + cmd.clip_w)));
            const int clip_y1 = std::min(static_cast<int>(h), static_cast<int>(std::ceil(cmd.clip_y + cmd.clip_h)));
            if (clip_x1 <= clip_x0 || clip_y1 <= clip_y0) continue;

            const CachedTexture* ui_tex = (!cmd.is_sdf && cmd.texture_id != 0ULL)
                ? resolve_texture(cmd.texture_id, assets)
                : nullptr;

            const uint32_t end_idx = std::min<uint32_t>(
                cmd.index_offset + cmd.index_count,
                static_cast<uint32_t>(idxs.size()));
            for (uint32_t ii = cmd.index_offset; ii + 2u < end_idx; ii += 3u) {
                const uint32_t i0 = idxs[ii];
                const uint32_t i1 = idxs[ii + 1u];
                const uint32_t i2 = idxs[ii + 2u];
                if (i0 >= verts.size() || i1 >= verts.size() || i2 >= verts.size()) continue;
                RhiUiVertex v0 = verts[i0];
                RhiUiVertex v1 = verts[i1];
                RhiUiVertex v2 = verts[i2];

                float area = (v1.pos[0] - v0.pos[0]) * (v2.pos[1] - v0.pos[1]) -
                             (v2.pos[0] - v0.pos[0]) * (v1.pos[1] - v0.pos[1]);
                if (std::abs(area) < 1e-5f) continue;
                if (area < 0.0f) {
                    std::swap(v1, v2);
                    area = -area;
                }
                const float inv_area = 1.0f / area;

                const int min_x = std::max(clip_x0, static_cast<int>(std::floor(std::min({v0.pos[0], v1.pos[0], v2.pos[0]}))));
                const int max_x = std::min(clip_x1 - 1, static_cast<int>(std::ceil(std::max({v0.pos[0], v1.pos[0], v2.pos[0]}))));
                const int min_y = std::max(clip_y0, static_cast<int>(std::floor(std::min({v0.pos[1], v1.pos[1], v2.pos[1]}))));
                const int max_y = std::min(clip_y1 - 1, static_cast<int>(std::ceil(std::max({v0.pos[1], v1.pos[1], v2.pos[1]}))));
                if (min_x > max_x || min_y > max_y) continue;

                float c0[4]{}, c1[4]{}, c2[4]{};
                unpack_rgba(v0.color, c0);
                unpack_rgba(v1.color, c1);
                unpack_rgba(v2.color, c2);

                const size_t sdf_needed = static_cast<size_t>(ui_overlay_->sdf_width) * static_cast<size_t>(ui_overlay_->sdf_height);
                const bool is_sdf = (v0.flags == 2u || cmd.is_sdf) &&
                                    ui_overlay_->sdf_width > 0u && ui_overlay_->sdf_height > 0u &&
                                    ui_overlay_->sdf_atlas_r8.size() >= sdf_needed;
                const bool is_textured = (!is_sdf && v0.flags == 1u && ui_tex != nullptr &&
                                          ui_tex->width > 0u && ui_tex->height > 0u);

                // Top-left tie-breaker rules to avoid double-blending shared diagonal edges on quads
                const float bias0 = is_top_left(v1.pos[0], v1.pos[1], v2.pos[0], v2.pos[1]) ? 0.0f : -1e-5f;
                const float bias1 = is_top_left(v2.pos[0], v2.pos[1], v0.pos[0], v0.pos[1]) ? 0.0f : -1e-5f;
                const float bias2 = is_top_left(v0.pos[0], v0.pos[1], v1.pos[0], v1.pos[1]) ? 0.0f : -1e-5f;

                // True screen-space UV partial derivatives (du/dx, dv/dy) for SDF derivative-AA
                const float dw0_dx = (v1.pos[1] - v2.pos[1]) * inv_area;
                const float dw1_dx = (v2.pos[1] - v0.pos[1]) * inv_area;
                const float dw2_dx = -(dw0_dx + dw1_dx);
                const float dw0_dy = (v2.pos[0] - v1.pos[0]) * inv_area;
                const float dw1_dy = (v0.pos[0] - v2.pos[0]) * inv_area;
                const float dw2_dy = -(dw0_dy + dw1_dy);
                const float du_dx = dw0_dx * v0.uv[0] + dw1_dx * v1.uv[0] + dw2_dx * v2.uv[0];
                const float dv_dy = dw0_dy * v0.uv[1] + dw1_dy * v1.uv[1] + dw2_dy * v2.uv[1];
                const float sdf_step_u = std::isfinite(du_dx) ? std::abs(du_dx) : 0.0f;
                const float sdf_step_v = std::isfinite(dv_dy) ? std::abs(dv_dy) : 0.0f;

                for (int y = min_y; y <= max_y; ++y) {
                    const float py = static_cast<float>(y) + 0.5f;
                    for (int x = min_x; x <= max_x; ++x) {
                        const float px = static_cast<float>(x) + 0.5f;
                        const float e0 = (v1.pos[0] - px) * (v2.pos[1] - py) - (v2.pos[0] - px) * (v1.pos[1] - py);
                        const float e1 = (v2.pos[0] - px) * (v0.pos[1] - py) - (v0.pos[0] - px) * (v2.pos[1] - py);
                        const float e2 = (v0.pos[0] - px) * (v1.pos[1] - py) - (v1.pos[0] - px) * (v0.pos[1] - py);
                        if (e0 + bias0 < 0.0f || e1 + bias1 < 0.0f || e2 + bias2 < 0.0f) continue;

                        const float w0 = e0 * inv_area;
                        const float w1 = e1 * inv_area;
                        const float w2 = 1.0f - w0 - w1;

                        float cr = w0 * c0[0] + w1 * c1[0] + w2 * c2[0];
                        float cg = w0 * c0[1] + w1 * c1[1] + w2 * c2[1];
                        float cb = w0 * c0[2] + w1 * c1[2] + w2 * c2[2];
                        float ca = w0 * c0[3] + w1 * c1[3] + w2 * c2[3];

                        if (is_textured) {
                            const float u = w0 * v0.uv[0] + w1 * v1.uv[0] + w2 * v2.uv[0];
                            const float v = w0 * v0.uv[1] + w1 * v1.uv[1] + w2 * v2.uv[1];
                            uint8_t tp[4]{};
                            sample_tex_rgba_raw(ui_tex, u, v, tp);
                            cr *= static_cast<float>(tp[0]) * (1.0f / 255.0f);
                            cg *= static_cast<float>(tp[1]) * (1.0f / 255.0f);
                            cb *= static_cast<float>(tp[2]) * (1.0f / 255.0f);
                            ca *= static_cast<float>(tp[3]) * (1.0f / 255.0f);
                        } else if (is_sdf) {
                            const float u = std::clamp(w0 * v0.uv[0] + w1 * v1.uv[0] + w2 * v2.uv[0], 0.0f, 1.0f);
                            const float v = std::clamp(w0 * v0.uv[1] + w1 * v1.uv[1] + w2 * v2.uv[1], 0.0f, 1.0f);
                            const float dist = sample_r8_bilinear(
                                ui_overlay_->sdf_atlas_r8, ui_overlay_->sdf_width, ui_overlay_->sdf_height, u, v);
                            const float dist_r = sample_r8_bilinear(
                                ui_overlay_->sdf_atlas_r8, ui_overlay_->sdf_width, ui_overlay_->sdf_height,
                                std::min(1.0f, u + std::max(sdf_step_u, 1.0f / static_cast<float>(ui_overlay_->sdf_width))), v);
                            const float dist_d = sample_r8_bilinear(
                                ui_overlay_->sdf_atlas_r8, ui_overlay_->sdf_width, ui_overlay_->sdf_height,
                                u, std::min(1.0f, v + std::max(sdf_step_v, 1.0f / static_cast<float>(ui_overlay_->sdf_height))));
                            const float fw = std::max(std::abs(dist_r - dist) + std::abs(dist_d - dist), 0.025f);
                            const float cov = sw_smoothstep(0.5f - fw, 0.5f + fw, dist);
                            ca *= cov;
                        }

                        if (ca <= 0.002f) continue;
                        uint8_t* dst = ldr_rgba8_ + (static_cast<size_t>(y) * w + static_cast<size_t>(x)) * 4u;
                        const float a = std::clamp(ca, 0.0f, 1.0f);
                        const float inv_a = 1.0f - a;
                        dst[0] = static_cast<uint8_t>(std::clamp(cr * 255.0f * a + static_cast<float>(dst[0]) * inv_a, 0.0f, 255.0f));
                        dst[1] = static_cast<uint8_t>(std::clamp(cg * 255.0f * a + static_cast<float>(dst[1]) * inv_a, 0.0f, 255.0f));
                        dst[2] = static_cast<uint8_t>(std::clamp(cb * 255.0f * a + static_cast<float>(dst[2]) * inv_a, 0.0f, 255.0f));
                        dst[3] = 255u;
                    }
                }
            }
        }
    }

    const auto t1 = std::chrono::steady_clock::now();
    stats.cpu_ms = std::chrono::duration<float, std::milli>(t1 - t0).count();
    stats.gpu_ms = stats.cpu_ms;
    stats.tracked_memory_bytes = tracked_bytes_;
    return stats;
}

Status SoftwareRhiBackend::readback_rgba8(
    std::vector<uint8_t>& out_rgba8,
    uint32_t& out_width,
    uint32_t& out_height) {
    if (!initialized_ || !ldr_rgba8_) {
        return std::unexpected(make_error(ErrorCode::InvalidArgument, "SoftwareRhiBackend not initialized"));
    }
    out_width = config_.width;
    out_height = config_.height;
    out_rgba8.assign(ldr_rgba8_, ldr_rgba8_ + ldr_bytes_);
    return {};
}

Status SoftwareRhiBackend::dump_ppm(const std::filesystem::path& out_path) {
    if (!initialized_ || !ldr_rgba8_) {
        return std::unexpected(make_error(ErrorCode::InvalidArgument, "SoftwareRhiBackend not initialized"));
    }
    return write_rgba8_ppm(out_path, std::span<const uint8_t>(ldr_rgba8_, ldr_bytes_),
                           config_.width, config_.height);
}

Status SoftwareRhiBackend::dump_png(const std::filesystem::path& out_path) {
    if (!initialized_ || !ldr_rgba8_) {
        return std::unexpected(make_error(ErrorCode::InvalidArgument, "SoftwareRhiBackend not initialized"));
    }
    assets::TextureData tex{};
    tex.width = config_.width;
    tex.height = config_.height;
    tex.mip_levels = 1u;
    tex.srgb = true;
    tex.format = assets::TextureFormat::RGBA8;
    tex.rgba8.assign(ldr_rgba8_, ldr_rgba8_ + ldr_bytes_);
    return assets::save_png(out_path, tex);
}

} // namespace stratum::rhi
