#include "stratum/rhi/backend_plan.hpp"
#include "stratum/assets/mesh.hpp"
#include "stratum/ecs/components.hpp"
#include "stratum/terrain/terrain_data.hpp"

#include <algorithm>
#include <array>
#include <format>
#include <unordered_map>

namespace stratum::rhi {

namespace {

// ============================================================================
// 1. Real Embedded HLSL SM 6.0 Shaders (Direct3D 12)
// ============================================================================
constexpr const char* kD3d12ShadowVsHlsl = R"HLSL(
cbuffer ShadowCB : register(b0, space0) {
    float4x4 u_light_mvp;
};
struct VSIn {
    float3 pos : POSITION;
    uint normal_oct : TEXCOORD0;
    uint tangent_oct : TEXCOORD1;
    uint uv_packed : TEXCOORD2;
};
float4 VSMain(VSIn vin) : SV_Position {
    return mul(u_light_mvp, float4(vin.pos, 1.0));
}
)HLSL";

constexpr const char* kD3d12ShadowPsHlsl = R"HLSL(
void PSMain(float4 pos : SV_Position) {
}
)HLSL";

constexpr const char* kD3d12SkyVsHlsl = R"HLSL(
struct SkyVSOut {
    float4 pos : SV_Position;
    float2 uv : TEXCOORD0;
};
SkyVSOut VSMain(uint vid : SV_VertexID) {
    SkyVSOut o;
    float2 p = float2((vid == 1u) ? 3.0 : -1.0, (vid == 2u) ? 3.0 : -1.0);
    o.pos = float4(p, 0.9999, 1.0);
    o.uv = float2(p.x * 0.5 + 0.5, 0.5 - p.y * 0.5);
    return o;
}
)HLSL";

constexpr const char* kD3d12SkyPsHlsl = R"HLSL(
cbuffer SceneCB : register(b0, space0) {
    float4x4 u_view_proj;
    float4x4 u_inv_view_proj;
    float4x4 u_light_vp;
    float4 u_cam_pos_exposure;
    float4 u_sun_dir_int;
    float4 u_sun_color_bias;
    float4 u_ambient_shadow;
    float4 u_fog_color_density;
    float4 u_fog_params;
    float4 u_sky_zenith;
    float4 u_sky_horizon;
};
struct SkyVSOut {
    float4 pos : SV_Position;
    float2 uv : TEXCOORD0;
};
float4 PSMain(SkyVSOut pin) : SV_Target0 {
    float t = saturate(pin.uv.y * 1.35);
    float3 col = lerp(u_sky_zenith.rgb, u_sky_horizon.rgb, t);
    if (u_sky_zenith.w > 0.5) {
        float2 ndc = float2(pin.uv.x * 2.0 - 1.0, 1.0 - pin.uv.y * 2.0);
        float4 wp = mul(u_inv_view_proj, float4(ndc, 1.0, 1.0));
        float3 rd = normalize(wp.xyz / max(abs(wp.w), 1e-4) - u_cam_pos_exposure.xyz);
        float3 sun_l = normalize(-u_sun_dir_int.xyz);
        float elev = saturate(rd.y);
        float3 rayleigh = lerp(float3(0.42, 0.62, 0.92), float3(0.06, 0.16, 0.42), pow(elev, 0.55));
        float cos_s = max(dot(rd, sun_l), 0.0);
        float mie = pow(cos_s, 12.0) * 0.35 + pow(cos_s, 256.0) * 8.0;
        col = rayleigh * 1.15 + u_sun_color_bias.rgb * mie;
    }
    return float4(col, 1.0);
}
)HLSL";

constexpr const char* kD3d12PbrVsHlsl = R"HLSL(
cbuffer SceneCB : register(b0, space0) {
    float4x4 u_view_proj;
    float4x4 u_inv_view_proj;
    float4x4 u_light_vp;
    float4 u_cam_pos_exposure;
    float4 u_sun_dir_int;
    float4 u_sun_color_bias;
    float4 u_ambient_shadow;
    float4 u_fog_color_density;
    float4 u_fog_params;
    float4 u_sky_zenith;
    float4 u_sky_horizon;
};
cbuffer DrawCB : register(b1, space0) {
    float4x4 u_model;
    float4x4 u_normal_mat;
    float4 u_base_color;
    float4 u_pbr_params;
    float4 u_emissive_color;
    uint4 u_tex_flags;
};
struct VSIn {
    float3 pos : POSITION;
    uint normal_oct : TEXCOORD0;
    uint tangent_oct : TEXCOORD1;
    uint uv_packed : TEXCOORD2;
};
struct VSOut {
    float4 clip_pos : SV_Position;
    float3 world_pos : TEXCOORD0;
    float3 world_normal : TEXCOORD1;
    float3 world_tangent : TEXCOORD2;
    float2 uv : TEXCOORD3;
};
float3 decode_oct_snorm16x2(uint packed_val) {
    int ix = int(packed_val << 16u) >> 16;
    int iy = int(packed_val) >> 16;
    float2 e = clamp(float2(float(ix), float(iy)) / 32767.0, -1.0, 1.0);
    float3 v = float3(e.x, e.y, 1.0 - abs(e.x) - abs(e.y));
    if (v.z < 0.0) {
        float2 s = float2(v.x >= 0.0 ? 1.0 : -1.0, v.y >= 0.0 ? 1.0 : -1.0);
        v.xy = (1.0 - abs(v.yx)) * s;
    }
    return normalize(v);
}
VSOut VSMain(VSIn vin) {
    VSOut o;
    float4 wp = mul(u_model, float4(vin.pos, 1.0));
    o.world_pos = wp.xyz;
    o.world_normal = normalize(mul((float3x3)u_normal_mat, decode_oct_snorm16x2(vin.normal_oct)));
    o.world_tangent = normalize(mul((float3x3)u_model, decode_oct_snorm16x2(vin.tangent_oct)));
    o.uv = float2(f16tof32(vin.uv_packed & 0xFFFFu), f16tof32(vin.uv_packed >> 16u));
    o.clip_pos = mul(u_view_proj, wp);
    return o;
}
)HLSL";

constexpr const char* kD3d12PbrPsHlsl = R"HLSL(
cbuffer SceneCB : register(b0, space0) {
    float4x4 u_view_proj;
    float4x4 u_inv_view_proj;
    float4x4 u_light_vp;
    float4 u_cam_pos_exposure;
    float4 u_sun_dir_int;
    float4 u_sun_color_bias;
    float4 u_ambient_shadow;
    float4 u_fog_color_density;
    float4 u_fog_params;
    float4 u_sky_zenith;
    float4 u_sky_horizon;
};
cbuffer DrawCB : register(b1, space0) {
    float4x4 u_model;
    float4x4 u_normal_mat;
    float4 u_base_color;
    float4 u_pbr_params;
    float4 u_emissive_color;
    uint4 u_tex_flags;
};
Texture2D<float4> t_albedo : register(t0, space0);
Texture2D<float4> t_normal : register(t1, space0);
Texture2D<float4> t_orm : register(t2, space0);
Texture2D<float4> t_emissive : register(t3, space0);
Texture2D<float> t_shadow : register(t4, space0);
SamplerState s_linear : register(s0, space0);
SamplerState s_point : register(s1, space0);

struct VSOut {
    float4 clip_pos : SV_Position;
    float3 world_pos : TEXCOORD0;
    float3 world_normal : TEXCOORD1;
    float3 world_tangent : TEXCOORD2;
    float2 uv : TEXCOORD3;
};

static const float kPi = 3.14159265359;

float dist_ggx(float3 N, float3 H, float r) {
    float a = r * r;
    float a2 = a * a;
    float ndh = max(dot(N, H), 0.0);
    float d = ndh * ndh * (a2 - 1.0) + 1.0;
    return a2 / max(kPi * d * d, 1e-5);
}

float geom_schlick(float ndx, float r) {
    float k = ((r + 1.0) * (r + 1.0)) * 0.125;
    return ndx / max(ndx * (1.0 - k) + k, 1e-5);
}

float3 fresnel_schlick(float ct, float3 F0) {
    return F0 + (1.0 - F0) * pow(saturate(1.0 - ct), 5.0);
}

float sample_shadow(float3 wp, float3 N, float3 L) {
    if (u_ambient_shadow.w < 0.5) return 1.0;
    float4 lc = mul(u_light_vp, float4(wp, 1.0));
    if (lc.w <= 1e-4) return 1.0;
    float3 p = lc.xyz / lc.w;
    float2 suv = float2(p.x * 0.5 + 0.5, 0.5 - p.y * 0.5);
    if (suv.x < 0.0 || suv.x > 1.0 || suv.y < 0.0 || suv.y > 1.0 || p.z < 0.0 || p.z > 1.0) return 1.0;
    float bias = max(u_sun_color_bias.w * (1.0 - max(dot(N, L), 0.0)) * 1.5, u_sun_color_bias.w * 0.35);
    float inv_r = max(u_sky_horizon.w, 1.0 / 2048.0);
    float vis = 0.0;
    vis += (p.z - bias <= t_shadow.SampleLevel(s_point, suv + float2(-0.5, -0.5) * inv_r, 0).r) ? 1.0 : 0.0;
    vis += (p.z - bias <= t_shadow.SampleLevel(s_point, suv + float2( 0.5, -0.5) * inv_r, 0).r) ? 1.0 : 0.0;
    vis += (p.z - bias <= t_shadow.SampleLevel(s_point, suv + float2(-0.5,  0.5) * inv_r, 0).r) ? 1.0 : 0.0;
    vis += (p.z - bias <= t_shadow.SampleLevel(s_point, suv + float2( 0.5,  0.5) * inv_r, 0).r) ? 1.0 : 0.0;
    return vis * 0.25;
}

float4 PSMain(VSOut pin) : SV_Target0 {
    float4 alb_s = (u_tex_flags.x != 0u) ? t_albedo.Sample(s_linear, pin.uv) : float4(1.0, 1.0, 1.0, 1.0);
    float alpha = u_base_color.a * alb_s.a;
    if (u_tex_flags.w == 1u && alpha < u_pbr_params.w) discard;

    float3 albedo = u_base_color.rgb * alb_s.rgb;
    float ao = 1.0;
    float metallic = saturate(u_pbr_params.x);
    float rough = clamp(u_pbr_params.y, 0.045, 1.0);
    if (u_tex_flags.z != 0u) {
        float3 orm = t_orm.Sample(s_linear, pin.uv).rgb;
        ao = orm.r;
        rough = clamp(rough * orm.g, 0.045, 1.0);
        metallic = saturate(max(metallic, orm.b));
    }

    float3 N = normalize(pin.world_normal);
    if (u_tex_flags.y != 0u) {
        float3 n_raw = t_normal.Sample(s_linear, pin.uv).xyz;
        float2 n_xy = n_raw.xy * 2.0 - 1.0;
        float n_z = (n_raw.z <= 0.001) ? sqrt(max(0.0, 1.0 - dot(n_xy, n_xy))) : (n_raw.z * 2.0 - 1.0);
        float3 T = normalize(pin.world_tangent - N * dot(N, pin.world_tangent));
        float3 B = cross(N, T);
        N = normalize(T * n_xy.x + B * n_xy.y + N * n_z);
    }

    float3 V = normalize(u_cam_pos_exposure.xyz - pin.world_pos);
    float3 L = normalize(-u_sun_dir_int.xyz);
    float ndl = max(dot(N, L), 0.0);
    float ndv = max(dot(N, V), 1e-4);
    float3 H = normalize(V + L);
    float3 F0 = lerp(float3(0.04, 0.04, 0.04), albedo, metallic);
    float D = dist_ggx(N, H, rough);
    float G = geom_schlick(ndv, rough) * geom_schlick(ndl, rough);
    float3 F = fresnel_schlick(max(dot(H, V), 0.0), F0);
    float3 spec = (D * G * F) / max(4.0 * ndv * ndl, 0.001);
    float3 kD = (1.0 - F) * (1.0 - metallic);
    float sh = sample_shadow(pin.world_pos, N, L);
    float3 direct = (kD * albedo / kPi + spec) * (u_sun_color_bias.rgb * u_sun_dir_int.w) * ndl * sh;

    float hemi = 0.5 * N.y + 0.5;
    float3 amb = lerp(u_ambient_shadow.rgb * 0.45, u_ambient_shadow.rgb * 1.45, hemi) * albedo * ao * (1.0 - metallic * 0.5);
    float3 em_tex = (u_emissive_color.w > 0.5) ? t_emissive.Sample(s_linear, pin.uv).rgb : float3(0.0, 0.0, 0.0);
    float3 em_term = (u_emissive_color.w > 0.5)
        ? (em_tex * max(u_pbr_params.z, 1.0) + albedo * u_pbr_params.z)
        : ((dot(u_emissive_color.rgb, float3(1.0, 1.0, 1.0)) > 1e-4) ? u_emissive_color.rgb * u_pbr_params.z : albedo * u_pbr_params.z);
    float3 color = amb + direct + em_term;

    if (u_fog_color_density.w > 0.0) {
        float cd = length(pin.world_pos - u_cam_pos_exposure.xyz);
        float fd = max(0.0, cd - u_fog_params.y);
        float hf = exp(-max(0.0, pin.world_pos.y) * u_fog_params.x);
        float ft = saturate(1.0 - exp(-fd * u_fog_color_density.w * 0.45 * hf));
        color = lerp(color, u_fog_color_density.rgb, min(ft, 0.85));
    }
    return float4(color, alpha);
}
)HLSL";

constexpr const char* kD3d12TerrainVsHlsl = R"HLSL(
cbuffer SceneCB : register(b0, space0) {
    float4x4 u_view_proj;
    float4x4 u_inv_view_proj;
    float4x4 u_light_vp;
    float4 u_cam_pos_exposure;
    float4 u_sun_dir_int;
    float4 u_sun_color_bias;
    float4 u_ambient_shadow;
    float4 u_fog_color_density;
    float4 u_fog_params;
    float4 u_sky_zenith;
    float4 u_sky_horizon;
};
cbuffer TerrainCB : register(b1, space0) {
    float4 u_offset;
};
struct TVIn {
    float3 pos : POSITION;
    float3 normal : NORMAL;
    float3 albedo : COLOR0;
    float2 rm : TEXCOORD0;
};
struct TVOut {
    float4 clip_pos : SV_Position;
    float3 world_pos : TEXCOORD0;
    float3 world_normal : TEXCOORD1;
    float3 albedo : COLOR0;
};
TVOut VSMain(TVIn vin) {
    TVOut o;
    float3 wp = vin.pos + u_offset.xyz;
    o.world_pos = wp;
    o.world_normal = normalize(vin.normal);
    o.albedo = vin.albedo;
    o.clip_pos = mul(u_view_proj, float4(wp, 1.0));
    return o;
}
)HLSL";

constexpr const char* kD3d12TerrainPsHlsl = R"HLSL(
cbuffer SceneCB : register(b0, space0) {
    float4x4 u_view_proj;
    float4x4 u_inv_view_proj;
    float4x4 u_light_vp;
    float4 u_cam_pos_exposure;
    float4 u_sun_dir_int;
    float4 u_sun_color_bias;
    float4 u_ambient_shadow;
    float4 u_fog_color_density;
    float4 u_fog_params;
    float4 u_sky_zenith;
    float4 u_sky_horizon;
};
Texture2D<float> t_shadow : register(t4, space0);
SamplerState s_point : register(s1, space0);
struct TVOut {
    float4 clip_pos : SV_Position;
    float3 world_pos : TEXCOORD0;
    float3 world_normal : TEXCOORD1;
    float3 albedo : COLOR0;
};
float4 PSMain(TVOut pin) : SV_Target0 {
    float3 N = normalize(pin.world_normal);
    float3 L = normalize(-u_sun_dir_int.xyz);
    float ndl = max(dot(N, L), 0.0);
    float sh = 1.0;
    if (u_ambient_shadow.w > 0.5) {
        float4 lc = mul(u_light_vp, float4(pin.world_pos, 1.0));
        if (lc.w > 1e-4) {
            float3 p = lc.xyz / lc.w;
            float2 suv = float2(p.x * 0.5 + 0.5, 0.5 - p.y * 0.5);
            if (suv.x >= 0.0 && suv.x <= 1.0 && suv.y >= 0.0 && suv.y <= 1.0 && p.z >= 0.0 && p.z <= 1.0) {
                float bias = max(u_sun_color_bias.w * (1.0 - ndl) * 1.5, u_sun_color_bias.w * 0.35);
                sh = (p.z - bias <= t_shadow.SampleLevel(s_point, suv, 0).r) ? 1.0 : 0.0;
            }
        }
    }
    float3 direct = (pin.albedo / 3.14159265359) * (u_sun_color_bias.rgb * u_sun_dir_int.w) * ndl * sh;
    float hemi = 0.5 * N.y + 0.5;
    float3 amb = lerp(u_ambient_shadow.rgb * 0.45, u_ambient_shadow.rgb * 1.45, hemi) * pin.albedo;
    return float4(amb + direct, 1.0);
}
)HLSL";

constexpr const char* kD3d12TonemapVsHlsl = R"HLSL(
struct TMOut {
    float4 pos : SV_Position;
    float2 uv : TEXCOORD0;
};
TMOut VSMain(uint vid : SV_VertexID) {
    TMOut o;
    float2 p = float2((vid == 1u) ? 3.0 : -1.0, (vid == 2u) ? 3.0 : -1.0);
    o.pos = float4(p, 0.0, 1.0);
    o.uv = float2(p.x * 0.5 + 0.5, 0.5 - p.y * 0.5);
    return o;
}
)HLSL";

constexpr const char* kD3d12TonemapPsHlsl = R"HLSL(
cbuffer TonemapCB : register(b0, space0) {
    float4 u_exposure_params;
};
Texture2D<float4> t_hdr : register(t0, space0);
SamplerState s_linear : register(s0, space0);
struct TMOut {
    float4 pos : SV_Position;
    float2 uv : TEXCOORD0;
};
float3 aces_filmic(float3 x) {
    return saturate((x * (2.51 * x + 0.03)) / (x * (2.43 * x + 0.59) + 0.14));
}
float3 linear_to_srgb(float3 c) {
    float3 lo = c * 12.92;
    float3 hi = 1.055 * pow(max(c, 0.0), 1.0 / 2.4) - 0.055;
    return lerp(lo, hi, step(0.0031308, c));
}
float4 PSMain(TMOut pin) : SV_Target0 {
    float3 hdr = t_hdr.Sample(s_linear, pin.uv).rgb;
    float3 mapped = aces_filmic(hdr * max(u_exposure_params.x, 0.01));
    return float4(linear_to_srgb(mapped), 1.0);
}
)HLSL";

constexpr const char* kD3d12UiVsHlsl = R"HLSL(
cbuffer UiCB : register(b0, space0) {
    float4 u_inv_viewport;
};
struct UiIn {
    float2 pos : POSITION;
    float2 uv : TEXCOORD0;
    uint color : COLOR0;
    uint flags : TEXCOORD1;
};
struct UiOut {
    float4 pos : SV_Position;
    float2 uv : TEXCOORD0;
    float4 color : COLOR0;
    nointerpolation uint flags : TEXCOORD1;
};
UiOut VSMain(UiIn vin) {
    UiOut o;
    float2 ndc = float2((vin.pos.x * u_inv_viewport.x) * 2.0 - 1.0,
                        1.0 - (vin.pos.y * u_inv_viewport.y) * 2.0);
    o.pos = float4(ndc, 0.0, 1.0);
    o.uv = vin.uv;
    o.color = float4(
        float(vin.color & 0xFFu) / 255.0,
        float((vin.color >> 8u) & 0xFFu) / 255.0,
        float((vin.color >> 16u) & 0xFFu) / 255.0,
        float((vin.color >> 24u) & 0xFFu) / 255.0);
    o.flags = vin.flags;
    return o;
}
)HLSL";

constexpr const char* kD3d12UiPsHlsl = R"HLSL(
Texture2D<float4> t_ui : register(t0, space0);
SamplerState s_linear : register(s0, space0);
struct UiOut {
    float4 pos : SV_Position;
    float2 uv : TEXCOORD0;
    float4 color : COLOR0;
    nointerpolation uint flags : TEXCOORD1;
};
float4 PSMain(UiOut pin) : SV_Target0 {
    if (pin.flags == 0u) return pin.color;
    if (pin.flags == 1u) return pin.color * t_ui.Sample(s_linear, pin.uv);
    float dist = t_ui.Sample(s_linear, pin.uv).r;
    float w = max(fwidth(dist), 0.02);
    float a = smoothstep(0.5 - w, 0.5 + w, dist);
    return float4(pin.color.rgb, pin.color.a * a);
}
)HLSL";

// ============================================================================
// 2. Real Embedded MSL 2.3 Unified Shader Library (Apple Metal)
// ============================================================================
constexpr const char* kMetalUnifiedMsl = R"MSL(#include <metal_stdlib>
using namespace metal;

struct MtlSceneUniforms {
    float4x4 view_proj;
    float4x4 inv_view_proj;
    float4x4 light_vp;
    float4 cam_pos_exposure;
    float4 sun_dir_int;
    float4 sun_color_bias;
    float4 ambient_shadow;
    float4 fog_color_density;
    float4 fog_params;
    float4 sky_zenith;
    float4 sky_horizon;
};

struct MtlDrawUniforms {
    float4x4 model;
    float4x4 normal_mat;
    float4 base_color;
    float4 pbr_params;
    float4 emissive_color;
    uint4 tex_flags;
};

struct MtlPackedVertex {
    float3 pos [[attribute(0)]];
    uint normal_oct [[attribute(1)]];
    uint tangent_oct [[attribute(2)]];
    uint uv_packed [[attribute(3)]];
};

static inline float3 decode_oct_snorm16x2(uint packed_val) {
    short ix = as_type<short>(ushort(packed_val & 0xFFFFu));
    short iy = as_type<short>(ushort(packed_val >> 16u));
    float2 e = clamp(float2(float(ix), float(iy)) / 32767.0f, -1.0f, 1.0f);
    float3 v = float3(e.x, e.y, 1.0f - abs(e.x) - abs(e.y));
    if (v.z < 0.0f) {
        float2 s = float2(v.x >= 0.0f ? 1.0f : -1.0f, v.y >= 0.0f ? 1.0f : -1.0f);
        v.xy = (1.0f - abs(v.yx)) * s;
    }
    return normalize(v);
}

static inline float2 unpack_half2x16(uint p) {
    half2 h = as_type<half2>(p);
    return float2(h);
}

vertex float4 shadow_vs(MtlPackedVertex in_v [[stage_in]],
                        constant float4x4& light_mvp [[buffer(1)]]) {
    return light_mvp * float4(in_v.pos, 1.0f);
}

struct SkyOut {
    float4 pos [[position]];
    float2 uv;
};

vertex SkyOut sky_vs(uint vid [[vertex_id]]) {
    SkyOut o;
    float2 p = float2((vid == 1u) ? 3.0f : -1.0f, (vid == 2u) ? 3.0f : -1.0f);
    o.pos = float4(p, 0.9999f, 1.0f);
    o.uv = float2(p.x * 0.5f + 0.5f, 0.5f - p.y * 0.5f);
    return o;
}

fragment float4 sky_fs(SkyOut in_f [[stage_in]],
                       constant MtlSceneUniforms& sc [[buffer(0)]]) {
    float t = clamp(in_f.uv.y * 1.35f, 0.0f, 1.0f);
    float3 col = mix(sc.sky_zenith.rgb, sc.sky_horizon.rgb, t);
    if (sc.sky_zenith.w > 0.5f) {
        float2 ndc = float2(in_f.uv.x * 2.0f - 1.0f, 1.0f - in_f.uv.y * 2.0f);
        float4 wp = sc.inv_view_proj * float4(ndc, 1.0f, 1.0f);
        float3 rd = normalize(wp.xyz / max(abs(wp.w), 1e-4f) - sc.cam_pos_exposure.xyz);
        float3 sun_l = normalize(-sc.sun_dir_int.xyz);
        float elev = clamp(rd.y, 0.0f, 1.0f);
        float3 rayleigh = mix(float3(0.42f, 0.62f, 0.92f), float3(0.06f, 0.16f, 0.42f), pow(elev, 0.55f));
        float cos_s = max(dot(rd, sun_l), 0.0f);
        float mie = pow(cos_s, 12.0f) * 0.35f + pow(cos_s, 256.0f) * 8.0f;
        col = rayleigh * 1.15f + sc.sun_color_bias.rgb * mie;
    }
    return float4(col, 1.0f);
}

struct PbrOut {
    float4 clip_pos [[position]];
    float3 world_pos;
    float3 world_normal;
    float3 world_tangent;
    float2 uv;
};

vertex PbrOut pbr_vs(MtlPackedVertex in_v [[stage_in]],
                     constant MtlSceneUniforms& sc [[buffer(1)]],
                     constant MtlDrawUniforms& dr [[buffer(2)]]) {
    PbrOut o;
    float4 wp = dr.model * float4(in_v.pos, 1.0f);
    o.world_pos = wp.xyz;
    float3x3 nmat = float3x3(dr.normal_mat[0].xyz, dr.normal_mat[1].xyz, dr.normal_mat[2].xyz);
    float3x3 mmat = float3x3(dr.model[0].xyz, dr.model[1].xyz, dr.model[2].xyz);
    o.world_normal = normalize(nmat * decode_oct_snorm16x2(in_v.normal_oct));
    o.world_tangent = normalize(mmat * decode_oct_snorm16x2(in_v.tangent_oct));
    o.uv = unpack_half2x16(in_v.uv_packed);
    o.clip_pos = sc.view_proj * wp;
    return o;
}

fragment float4 pbr_fs(PbrOut in_f [[stage_in]],
                       constant MtlSceneUniforms& sc [[buffer(0)]],
                       constant MtlDrawUniforms& dr [[buffer(1)]],
                       texture2d<float> t_albedo [[texture(0)]],
                       texture2d<float> t_normal [[texture(1)]],
                       texture2d<float> t_orm [[texture(2)]],
                       texture2d<float> t_emissive [[texture(3)]],
                       depth2d<float> t_shadow [[texture(4)]],
                       sampler s_linear [[sampler(0)]],
                       sampler s_point [[sampler(1)]]) {
    constexpr float kPi = 3.14159265359f;
    float4 alb_s = (dr.tex_flags.x != 0u) ? t_albedo.sample(s_linear, in_f.uv) : float4(1.0f);
    float alpha = dr.base_color.a * alb_s.a;
    if (dr.tex_flags.w == 1u && alpha < dr.pbr_params.w) discard_fragment();

    float3 albedo = dr.base_color.rgb * alb_s.rgb;
    float ao = 1.0f;
    float metallic = clamp(dr.pbr_params.x, 0.0f, 1.0f);
    float rough = clamp(dr.pbr_params.y, 0.045f, 1.0f);
    if (dr.tex_flags.z != 0u) {
        float3 orm = t_orm.sample(s_linear, in_f.uv).rgb;
        ao = orm.r;
        rough = clamp(rough * orm.g, 0.045f, 1.0f);
        metallic = clamp(max(metallic, orm.b), 0.0f, 1.0f);
    }

    float3 N = normalize(in_f.world_normal);
    if (dr.tex_flags.y != 0u) {
        float3 nr = t_normal.sample(s_linear, in_f.uv).xyz;
        float2 nxy = nr.xy * 2.0f - 1.0f;
        float nz = (nr.z <= 0.001f) ? sqrt(max(0.0f, 1.0f - dot(nxy, nxy))) : (nr.z * 2.0f - 1.0f);
        float3 T = normalize(in_f.world_tangent - N * dot(N, in_f.world_tangent));
        float3 B = cross(N, T);
        N = normalize(T * nxy.x + B * nxy.y + N * nz);
    }

    float3 V = normalize(sc.cam_pos_exposure.xyz - in_f.world_pos);
    float3 L = normalize(-sc.sun_dir_int.xyz);
    float ndl = max(dot(N, L), 0.0f);
    float ndv = max(dot(N, V), 1e-4f);
    float3 H = normalize(V + L);
    float3 F0 = mix(float3(0.04f), albedo, metallic);
    float a = rough * rough;
    float a2 = a * a;
    float ndh = max(dot(N, H), 0.0f);
    float d_den = ndh * ndh * (a2 - 1.0f) + 1.0f;
    float D = a2 / max(kPi * d_den * d_den, 1e-5f);
    float k = ((rough + 1.0f) * (rough + 1.0f)) * 0.125f;
    float G = (ndv / max(ndv * (1.0f - k) + k, 1e-5f)) * (ndl / max(ndl * (1.0f - k) + k, 1e-5f));
    float3 F = F0 + (1.0f - F0) * pow(clamp(1.0f - max(dot(H, V), 0.0f), 0.0f, 1.0f), 5.0f);
    float3 spec = (D * G * F) / max(4.0f * ndv * ndl, 0.001f);
    float3 kD = (float3(1.0f) - F) * (1.0f - metallic);

    float sh = 1.0f;
    if (sc.ambient_shadow.w > 0.5f) {
        float4 lc = sc.light_vp * float4(in_f.world_pos, 1.0f);
        if (lc.w > 1e-4f) {
            float3 p = lc.xyz / lc.w;
            float2 suv = float2(p.x * 0.5f + 0.5f, 0.5f - p.y * 0.5f);
            if (suv.x >= 0.0f && suv.x <= 1.0f && suv.y >= 0.0f && suv.y <= 1.0f && p.z >= 0.0f && p.z <= 1.0f) {
                float bias = max(sc.sun_color_bias.w * (1.0f - ndl) * 1.5f, sc.sun_color_bias.w * 0.35f);
                float inv_r = max(sc.sky_horizon.w, 1.0f / 2048.0f);
                float vis = 0.0f;
                vis += (p.z - bias <= t_shadow.sample(s_point, suv + float2(-0.5f, -0.5f) * inv_r)) ? 1.0f : 0.0f;
                vis += (p.z - bias <= t_shadow.sample(s_point, suv + float2( 0.5f, -0.5f) * inv_r)) ? 1.0f : 0.0f;
                vis += (p.z - bias <= t_shadow.sample(s_point, suv + float2(-0.5f,  0.5f) * inv_r)) ? 1.0f : 0.0f;
                vis += (p.z - bias <= t_shadow.sample(s_point, suv + float2( 0.5f,  0.5f) * inv_r)) ? 1.0f : 0.0f;
                sh = vis * 0.25f;
            }
        }
    }

    float3 direct = (kD * albedo / kPi + spec) * (sc.sun_color_bias.rgb * sc.sun_dir_int.w) * ndl * sh;
    float hemi = 0.5f * N.y + 0.5f;
    float3 amb = mix(sc.ambient_shadow.rgb * 0.45f, sc.ambient_shadow.rgb * 1.45f, hemi) * albedo * ao * (1.0f - metallic * 0.5f);
    float3 em_tex = (dr.emissive_color.w > 0.5f) ? t_emissive.sample(s_linear, in_f.uv).rgb : float3(0.0f);
    float3 em_term = (dr.emissive_color.w > 0.5f)
        ? (em_tex * max(dr.pbr_params.z, 1.0f) + albedo * dr.pbr_params.z)
        : ((dot(dr.emissive_color.rgb, float3(1.0f)) > 1e-4f) ? dr.emissive_color.rgb * dr.pbr_params.z : albedo * dr.pbr_params.z);
    float3 color = amb + direct + em_term;
    if (sc.fog_color_density.w > 0.0f) {
        float cd = length(in_f.world_pos - sc.cam_pos_exposure.xyz);
        float fd = max(0.0f, cd - sc.fog_params.y);
        float hf = exp(-max(0.0f, in_f.world_pos.y) * sc.fog_params.x);
        float ft = clamp(1.0f - exp(-fd * sc.fog_color_density.w * 0.45f * hf), 0.0f, 0.85f);
        color = mix(color, sc.fog_color_density.rgb, ft);
    }
    return float4(color, alpha);
}

struct MtlTerrainVertex {
    float3 pos [[attribute(0)]];
    float3 normal [[attribute(1)]];
    float3 albedo [[attribute(2)]];
    float2 rm [[attribute(3)]];
};

struct TerrainOut {
    float4 clip_pos [[position]];
    float3 world_pos;
    float3 world_normal;
    float3 albedo;
};

vertex TerrainOut terrain_vs(MtlTerrainVertex in_v [[stage_in]],
                             constant MtlSceneUniforms& sc [[buffer(1)]],
                             constant float4& offset [[buffer(2)]]) {
    TerrainOut o;
    float3 wp = in_v.pos + offset.xyz;
    o.world_pos = wp;
    o.world_normal = normalize(in_v.normal);
    o.albedo = in_v.albedo;
    o.clip_pos = sc.view_proj * float4(wp, 1.0f);
    return o;
}

fragment float4 terrain_fs(TerrainOut in_f [[stage_in]],
                           constant MtlSceneUniforms& sc [[buffer(0)]],
                           depth2d<float> t_shadow [[texture(4)]],
                           sampler s_point [[sampler(1)]]) {
    float3 N = normalize(in_f.world_normal);
    float3 L = normalize(-sc.sun_dir_int.xyz);
    float ndl = max(dot(N, L), 0.0f);
    float sh = 1.0f;
    if (sc.ambient_shadow.w > 0.5f) {
        float4 lc = sc.light_vp * float4(in_f.world_pos, 1.0f);
        if (lc.w > 1e-4f) {
            float3 p = lc.xyz / lc.w;
            float2 suv = float2(p.x * 0.5f + 0.5f, 0.5f - p.y * 0.5f);
            if (suv.x >= 0.0f && suv.x <= 1.0f && suv.y >= 0.0f && suv.y <= 1.0f && p.z >= 0.0f && p.z <= 1.0f) {
                float bias = max(sc.sun_color_bias.w * (1.0f - ndl) * 1.5f, sc.sun_color_bias.w * 0.35f);
                sh = (p.z - bias <= t_shadow.sample(s_point, suv)) ? 1.0f : 0.0f;
            }
        }
    }
    float3 direct = (in_f.albedo / 3.14159265359f) * (sc.sun_color_bias.rgb * sc.sun_dir_int.w) * ndl * sh;
    float hemi = 0.5f * N.y + 0.5f;
    float3 amb = mix(sc.ambient_shadow.rgb * 0.45f, sc.ambient_shadow.rgb * 1.45f, hemi) * in_f.albedo;
    return float4(amb + direct, 1.0f);
}

vertex SkyOut tonemap_vs(uint vid [[vertex_id]]) {
    SkyOut o;
    float2 p = float2((vid == 1u) ? 3.0f : -1.0f, (vid == 2u) ? 3.0f : -1.0f);
    o.pos = float4(p, 0.0f, 1.0f);
    o.uv = float2(p.x * 0.5f + 0.5f, 0.5f - p.y * 0.5f);
    return o;
}

fragment float4 tonemap_fs(SkyOut in_f [[stage_in]],
                           constant float4& exposure_params [[buffer(0)]],
                           texture2d<float> t_hdr [[texture(0)]],
                           sampler s_linear [[sampler(0)]]) {
    float3 hdr = t_hdr.sample(s_linear, in_f.uv).rgb * max(exposure_params.x, 0.01f);
    float3 m = clamp((hdr * (2.51f * hdr + 0.03f)) / (hdr * (2.43f * hdr + 0.59f) + 0.14f), 0.0f, 1.0f);
    float3 lo = m * 12.92f;
    float3 hi = 1.055f * pow(max(m, float3(0.0f)), float3(1.0f / 2.4f)) - 0.055f;
    return float4(mix(lo, hi, step(float3(0.0031308f), m)), 1.0f);
}

struct MtlUiVertex {
    float2 pos [[attribute(0)]];
    float2 uv [[attribute(1)]];
    uint color [[attribute(2)]];
    uint flags [[attribute(3)]];
};

struct UiOut {
    float4 pos [[position]];
    float2 uv;
    float4 color;
    uint flags [[flat]];
};

vertex UiOut ui_vs(MtlUiVertex in_v [[stage_in]],
                   constant float4& inv_viewport [[buffer(1)]]) {
    UiOut o;
    float2 ndc = float2((in_v.pos.x * inv_viewport.x) * 2.0f - 1.0f,
                        1.0f - (in_v.pos.y * inv_viewport.y) * 2.0f);
    o.pos = float4(ndc, 0.0f, 1.0f);
    o.uv = in_v.uv;
    o.color = float4(
        float(in_v.color & 0xFFu) / 255.0f,
        float((in_v.color >> 8u) & 0xFFu) / 255.0f,
        float((in_v.color >> 16u) & 0xFFu) / 255.0f,
        float((in_v.color >> 24u) & 0xFFu) / 255.0f);
    o.flags = in_v.flags;
    return o;
}

fragment float4 ui_fs(UiOut in_f [[stage_in]],
                      texture2d<float> t_ui [[texture(0)]],
                      sampler s_linear [[sampler(0)]]) {
    if (in_f.flags == 0u) return in_f.color;
    if (in_f.flags == 1u) return in_f.color * t_ui.sample(s_linear, in_f.uv);
    float dist = t_ui.sample(s_linear, in_f.uv).r;
    float w = max(fwidth(dist), 0.02f);
    float a = smoothstep(0.5f - w, 0.5f + w, dist);
    return float4(in_f.color.rgb, in_f.color.a * a);
}
)MSL";

// ============================================================================
// 3. Real Embedded WGSL Shader Modules (WebGPU / Dawn / Emscripten)
// ============================================================================
constexpr const char* kWgpuShadowWgsl = R"WGSL(
struct ShadowUniforms {
    light_mvp: mat4x4<f32>,
};
@group(0) @binding(0) var<uniform> u_shadow: ShadowUniforms;

@vertex fn vs_main(@location(0) in_pos: vec3<f32>) -> @builtin(position) vec4<f32> {
    return u_shadow.light_mvp * vec4<f32>(in_pos, 1.0);
}
)WGSL";

constexpr const char* kWgpuSkyWgsl = R"WGSL(
struct SceneUniforms {
    view_proj: mat4x4<f32>,
    inv_view_proj: mat4x4<f32>,
    light_vp: mat4x4<f32>,
    cam_pos_exposure: vec4<f32>,
    sun_dir_int: vec4<f32>,
    sun_color_bias: vec4<f32>,
    ambient_shadow: vec4<f32>,
    fog_color_density: vec4<f32>,
    fog_params: vec4<f32>,
    sky_zenith: vec4<f32>,
    sky_horizon: vec4<f32>,
};
@group(0) @binding(0) var<uniform> u_scene: SceneUniforms;

struct SkyOut {
    @builtin(position) pos: vec4<f32>,
    @location(0) uv: vec2<f32>,
};

@vertex fn vs_main(@builtin(vertex_index) vid: u32) -> SkyOut {
    var o: SkyOut;
    let px = select(-1.0, 3.0, vid == 1u);
    let py = select(-1.0, 3.0, vid == 2u);
    o.pos = vec4<f32>(px, py, 0.9999, 1.0);
    o.uv = vec2<f32>(px * 0.5 + 0.5, 0.5 - py * 0.5);
    return o;
}

@fragment fn fs_main(in_f: SkyOut) -> @location(0) vec4<f32> {
    let t = clamp(in_f.uv.y * 1.35, 0.0, 1.0);
    var col = mix(u_scene.sky_zenith.rgb, u_scene.sky_horizon.rgb, t);
    if (u_scene.sky_zenith.w > 0.5) {
        let ndc = vec2<f32>(in_f.uv.x * 2.0 - 1.0, 1.0 - in_f.uv.y * 2.0);
        let wp = u_scene.inv_view_proj * vec4<f32>(ndc, 1.0, 1.0);
        let rd = normalize(wp.xyz / max(abs(wp.w), 1e-4) - u_scene.cam_pos_exposure.xyz);
        let sun_l = normalize(-u_scene.sun_dir_int.xyz);
        let elev = clamp(rd.y, 0.0, 1.0);
        let rayleigh = mix(vec3<f32>(0.42, 0.62, 0.92), vec3<f32>(0.06, 0.16, 0.42), pow(elev, 0.55));
        let cos_s = max(dot(rd, sun_l), 0.0);
        let mie = pow(cos_s, 12.0) * 0.35 + pow(cos_s, 256.0) * 8.0;
        col = rayleigh * 1.15 + u_scene.sun_color_bias.rgb * mie;
    }
    return vec4<f32>(col, 1.0);
}
)WGSL";

constexpr const char* kWgpuPbrWgsl = R"WGSL(
struct SceneUniforms {
    view_proj: mat4x4<f32>,
    inv_view_proj: mat4x4<f32>,
    light_vp: mat4x4<f32>,
    cam_pos_exposure: vec4<f32>,
    sun_dir_int: vec4<f32>,
    sun_color_bias: vec4<f32>,
    ambient_shadow: vec4<f32>,
    fog_color_density: vec4<f32>,
    fog_params: vec4<f32>,
    sky_zenith: vec4<f32>,
    sky_horizon: vec4<f32>,
};
struct DrawUniforms {
    model: mat4x4<f32>,
    normal_mat: mat4x4<f32>,
    base_color: vec4<f32>,
    pbr_params: vec4<f32>,
    emissive_color: vec4<f32>,
    tex_flags: vec4<u32>,
};
@group(0) @binding(0) var<uniform> u_scene: SceneUniforms;
@group(0) @binding(1) var<uniform> u_draw: DrawUniforms;
@group(1) @binding(0) var t_albedo: texture_2d<f32>;
@group(1) @binding(1) var t_normal: texture_2d<f32>;
@group(1) @binding(2) var t_orm: texture_2d<f32>;
@group(1) @binding(3) var t_emissive: texture_2d<f32>;
@group(1) @binding(4) var t_shadow: texture_depth_2d;
@group(1) @binding(5) var s_linear: sampler;
@group(1) @binding(6) var s_shadow: sampler_comparison;

struct PbrVSIn {
    @location(0) pos: vec3<f32>,
    @location(1) normal_oct: u32,
    @location(2) tangent_oct: u32,
    @location(3) uv_packed: u32,
};
struct PbrVSOut {
    @builtin(position) clip_pos: vec4<f32>,
    @location(0) world_pos: vec3<f32>,
    @location(1) world_normal: vec3<f32>,
    @location(2) world_tangent: vec3<f32>,
    @location(3) uv: vec2<f32>,
};

fn decode_oct_snorm16x2(packed_val: u32) -> vec3<f32> {
    let e = unpack2x16snorm(packed_val);
    var v = vec3<f32>(e.x, e.y, 1.0 - abs(e.x) - abs(e.y));
    if (v.z < 0.0) {
        let sx = select(-1.0, 1.0, v.x >= 0.0);
        let sy = select(-1.0, 1.0, v.y >= 0.0);
        v = vec3<f32>((1.0 - abs(v.y)) * sx, (1.0 - abs(v.x)) * sy, v.z);
    }
    return normalize(v);
}

@vertex fn vs_main(vin: PbrVSIn) -> PbrVSOut {
    var o: PbrVSOut;
    let wp = u_draw.model * vec4<f32>(vin.pos, 1.0);
    o.world_pos = wp.xyz;
    let n3 = mat3x3<f32>(u_draw.normal_mat[0].xyz, u_draw.normal_mat[1].xyz, u_draw.normal_mat[2].xyz);
    let m3 = mat3x3<f32>(u_draw.model[0].xyz, u_draw.model[1].xyz, u_draw.model[2].xyz);
    o.world_normal = normalize(n3 * decode_oct_snorm16x2(vin.normal_oct));
    o.world_tangent = normalize(m3 * decode_oct_snorm16x2(vin.tangent_oct));
    o.uv = unpack2x16float(vin.uv_packed);
    o.clip_pos = u_scene.view_proj * wp;
    return o;
}

@fragment fn fs_main(pin: PbrVSOut) -> @location(0) vec4<f32> {
    let kPi: f32 = 3.14159265359;
    let alb_s = select(vec4<f32>(1.0), textureSample(t_albedo, s_linear, pin.uv), u_draw.tex_flags.x != 0u);
    let alpha = u_draw.base_color.a * alb_s.a;
    if (u_draw.tex_flags.w == 1u && alpha < u_draw.pbr_params.w) {
        discard;
    }
    let albedo = u_draw.base_color.rgb * alb_s.rgb;
    var ao: f32 = 1.0;
    var metallic: f32 = clamp(u_draw.pbr_params.x, 0.0, 1.0);
    var rough: f32 = clamp(u_draw.pbr_params.y, 0.045, 1.0);
    if (u_draw.tex_flags.z != 0u) {
        let orm = textureSample(t_orm, s_linear, pin.uv).rgb;
        ao = orm.r;
        rough = clamp(rough * orm.g, 0.045, 1.0);
        metallic = clamp(max(metallic, orm.b), 0.0, 1.0);
    }
    var N = normalize(pin.world_normal);
    if (u_draw.tex_flags.y != 0u) {
        let nr = textureSample(t_normal, s_linear, pin.uv).xyz;
        let nxy = nr.xy * 2.0 - vec2<f32>(1.0);
        let nz = select(nr.z * 2.0 - 1.0, sqrt(max(0.0, 1.0 - dot(nxy, nxy))), nr.z <= 0.001);
        let T = normalize(pin.world_tangent - N * dot(N, pin.world_tangent));
        let B = cross(N, T);
        N = normalize(T * nxy.x + B * nxy.y + N * nz);
    }
    let V = normalize(u_scene.cam_pos_exposure.xyz - pin.world_pos);
    let L = normalize(-u_scene.sun_dir_int.xyz);
    let ndl = max(dot(N, L), 0.0);
    let ndv = max(dot(N, V), 1e-4);
    let H = normalize(V + L);
    let F0 = mix(vec3<f32>(0.04), albedo, metallic);
    let a = rough * rough;
    let a2 = a * a;
    let ndh = max(dot(N, H), 0.0);
    let d_den = ndh * ndh * (a2 - 1.0) + 1.0;
    let D = a2 / max(kPi * d_den * d_den, 1e-5);
    let k = ((rough + 1.0) * (rough + 1.0)) * 0.125;
    let G = (ndv / max(ndv * (1.0 - k) + k, 1e-5)) * (ndl / max(ndl * (1.0 - k) + k, 1e-5));
    let F = F0 + (vec3<f32>(1.0) - F0) * pow(clamp(1.0 - max(dot(H, V), 0.0), 0.0, 1.0), 5.0);
    let spec = (D * G * F) / max(4.0 * ndv * ndl, 0.001);
    let kD = (vec3<f32>(1.0) - F) * (1.0 - metallic);

    let lc = u_scene.light_vp * vec4<f32>(pin.world_pos, 1.0);
    let lp = lc.xyz / max(lc.w, 1e-4);
    let suv = vec2<f32>(lp.x * 0.5 + 0.5, 0.5 - lp.y * 0.5);
    let in_sh = (u_scene.ambient_shadow.w > 0.5) && (lc.w > 1e-4) &&
                (suv.x >= 0.0) && (suv.x <= 1.0) && (suv.y >= 0.0) && (suv.y <= 1.0) &&
                (lp.z >= 0.0) && (lp.z <= 1.0);
    let bias = max(u_scene.sun_color_bias.w * (1.0 - ndl) * 1.5, u_scene.sun_color_bias.w * 0.35);
    let sh_cmp = textureSampleCompare(t_shadow, s_shadow, clamp(suv, vec2<f32>(0.0), vec2<f32>(1.0)), clamp(lp.z - bias, 0.0, 1.0));
    let sh = select(1.0, sh_cmp, in_sh);

    let direct = (kD * albedo / kPi + spec) * (u_scene.sun_color_bias.rgb * u_scene.sun_dir_int.w) * ndl * sh;
    let hemi = 0.5 * N.y + 0.5;
    let amb = mix(u_scene.ambient_shadow.rgb * 0.45, u_scene.ambient_shadow.rgb * 1.45, hemi) * albedo * ao * (1.0 - metallic * 0.5);
    let em_tex = select(vec3<f32>(0.0), textureSample(t_emissive, s_linear, pin.uv).rgb, u_draw.emissive_color.w > 0.5);
    let em_term = select(albedo * u_draw.pbr_params.z, em_tex * max(u_draw.pbr_params.z, 1.0) + albedo * u_draw.pbr_params.z, u_draw.emissive_color.w > 0.5);
    return vec4<f32>(amb + direct + em_term, alpha);
}
)WGSL";

constexpr const char* kWgpuTerrainWgsl = R"WGSL(
struct SceneUniforms {
    view_proj: mat4x4<f32>,
    inv_view_proj: mat4x4<f32>,
    light_vp: mat4x4<f32>,
    cam_pos_exposure: vec4<f32>,
    sun_dir_int: vec4<f32>,
    sun_color_bias: vec4<f32>,
    ambient_shadow: vec4<f32>,
    fog_color_density: vec4<f32>,
    fog_params: vec4<f32>,
    sky_zenith: vec4<f32>,
    sky_horizon: vec4<f32>,
};
struct TerrainUniforms {
    offset: vec4<f32>,
};
@group(0) @binding(0) var<uniform> u_scene: SceneUniforms;
@group(0) @binding(1) var<uniform> u_terrain: TerrainUniforms;

struct TVIn {
    @location(0) pos: vec3<f32>,
    @location(1) normal: vec3<f32>,
    @location(2) albedo: vec3<f32>,
    @location(3) rm: vec2<f32>,
};
struct TVOut {
    @builtin(position) clip_pos: vec4<f32>,
    @location(0) world_normal: vec3<f32>,
    @location(1) albedo: vec3<f32>,
};

@vertex fn vs_main(vin: TVIn) -> TVOut {
    var o: TVOut;
    let wp = vin.pos + u_terrain.offset.xyz;
    o.world_normal = normalize(vin.normal);
    o.albedo = vin.albedo;
    o.clip_pos = u_scene.view_proj * vec4<f32>(wp, 1.0);
    return o;
}

@fragment fn fs_main(pin: TVOut) -> @location(0) vec4<f32> {
    let N = normalize(pin.world_normal);
    let L = normalize(-u_scene.sun_dir_int.xyz);
    let ndl = max(dot(N, L), 0.0);
    let direct = (pin.albedo / 3.14159265359) * (u_scene.sun_color_bias.rgb * u_scene.sun_dir_int.w) * ndl;
    let hemi = 0.5 * N.y + 0.5;
    let amb = mix(u_scene.ambient_shadow.rgb * 0.45, u_scene.ambient_shadow.rgb * 1.45, hemi) * pin.albedo;
    return vec4<f32>(amb + direct, 1.0);
}
)WGSL";

constexpr const char* kWgpuTonemapWgsl = R"WGSL(
struct TonemapUniforms {
    exposure_params: vec4<f32>,
};
@group(0) @binding(0) var<uniform> u_tm: TonemapUniforms;
@group(0) @binding(1) var t_hdr: texture_2d<f32>;
@group(0) @binding(2) var s_linear: sampler;

struct TMOut {
    @builtin(position) pos: vec4<f32>,
    @location(0) uv: vec2<f32>,
};

@vertex fn vs_main(@builtin(vertex_index) vid: u32) -> TMOut {
    var o: TMOut;
    let px = select(-1.0, 3.0, vid == 1u);
    let py = select(-1.0, 3.0, vid == 2u);
    o.pos = vec4<f32>(px, py, 0.0, 1.0);
    o.uv = vec2<f32>(px * 0.5 + 0.5, 0.5 - py * 0.5);
    return o;
}

@fragment fn fs_main(pin: TMOut) -> @location(0) vec4<f32> {
    let hdr = textureSample(t_hdr, s_linear, pin.uv).rgb * max(u_tm.exposure_params.x, 0.01);
    let m = clamp((hdr * (2.51 * hdr + 0.03)) / (hdr * (2.43 * hdr + 0.59) + 0.14), vec3<f32>(0.0), vec3<f32>(1.0));
    let lo = m * 12.92;
    let hi = 1.055 * pow(max(m, vec3<f32>(0.0)), vec3<f32>(1.0 / 2.4)) - vec3<f32>(0.055);
    let srgb = mix(lo, hi, step(vec3<f32>(0.0031308), m));
    return vec4<f32>(srgb, 1.0);
}
)WGSL";

constexpr const char* kWgpuUiWgsl = R"WGSL(
struct UiUniforms {
    inv_viewport: vec4<f32>,
};
@group(0) @binding(0) var<uniform> u_ui: UiUniforms;
@group(0) @binding(1) var t_ui: texture_2d<f32>;
@group(0) @binding(2) var s_linear: sampler;

struct UiVSIn {
    @location(0) pos: vec2<f32>,
    @location(1) uv: vec2<f32>,
    @location(2) color: u32,
    @location(3) flags: u32,
};
struct UiVSOut {
    @builtin(position) pos: vec4<f32>,
    @location(0) uv: vec2<f32>,
    @location(1) color: vec4<f32>,
    @location(2) @interpolate(flat) flags: u32,
};

@vertex fn vs_main(vin: UiVSIn) -> UiVSOut {
    var o: UiVSOut;
    let ndc = vec2<f32>((vin.pos.x * u_ui.inv_viewport.x) * 2.0 - 1.0,
                        1.0 - (vin.pos.y * u_ui.inv_viewport.y) * 2.0);
    o.pos = vec4<f32>(ndc, 0.0, 1.0);
    o.uv = vin.uv;
    o.color = unpack4x8unorm(vin.color);
    o.flags = vin.flags;
    return o;
}

@fragment fn fs_main(pin: UiVSOut) -> @location(0) vec4<f32> {
    let sampled = textureSample(t_ui, s_linear, pin.uv);
    if (pin.flags == 0u) {
        return pin.color;
    }
    if (pin.flags == 1u) {
        return pin.color * sampled;
    }
    let dist = sampled.r;
    let w = max(fwidth(dist), 0.02);
    let a = smoothstep(0.5 - w, 0.5 + w, dist);
    return vec4<f32>(pin.color.rgb, pin.color.a * a);
}
)WGSL";

D3d12ResourceState to_d3d12_state(BackendResourceState s) noexcept {
    switch (s) {
        case BackendResourceState::Undefined:
        case BackendResourceState::Common:       return D3d12ResourceState::Common;
        case BackendResourceState::RenderTarget: return D3d12ResourceState::RenderTarget;
        case BackendResourceState::DepthWrite:   return D3d12ResourceState::DepthWrite;
        case BackendResourceState::DepthRead:    return D3d12ResourceState::DepthRead;
        case BackendResourceState::ShaderRead:   return D3d12ResourceState::PixelShaderResource;
        case BackendResourceState::CopySource:   return D3d12ResourceState::CopySource;
        case BackendResourceState::CopyDest:     return D3d12ResourceState::CopyDest;
        case BackendResourceState::Present:      return D3d12ResourceState::Present;
    }
    return D3d12ResourceState::Common;
}

} // namespace

const BackendEmbeddedShaderSet& d3d12_embedded_hlsl_shaders() noexcept {
    static const BackendEmbeddedShaderSet kSet{
        .shadow_vs = kD3d12ShadowVsHlsl,
        .shadow_ps = kD3d12ShadowPsHlsl,
        .sky_vs = kD3d12SkyVsHlsl,
        .sky_ps = kD3d12SkyPsHlsl,
        .pbr_vs = kD3d12PbrVsHlsl,
        .pbr_ps = kD3d12PbrPsHlsl,
        .terrain_vs = kD3d12TerrainVsHlsl,
        .terrain_ps = kD3d12TerrainPsHlsl,
        .tonemap_vs = kD3d12TonemapVsHlsl,
        .tonemap_ps = kD3d12TonemapPsHlsl,
        .ui_vs = kD3d12UiVsHlsl,
        .ui_ps = kD3d12UiPsHlsl,
        .combined_library = {}
    };
    return kSet;
}

const BackendEmbeddedShaderSet& metal_embedded_msl_shaders() noexcept {
    static const BackendEmbeddedShaderSet kSet{
        .shadow_vs = kMetalUnifiedMsl,
        .shadow_ps = {},
        .sky_vs = kMetalUnifiedMsl,
        .sky_ps = kMetalUnifiedMsl,
        .pbr_vs = kMetalUnifiedMsl,
        .pbr_ps = kMetalUnifiedMsl,
        .terrain_vs = kMetalUnifiedMsl,
        .terrain_ps = kMetalUnifiedMsl,
        .tonemap_vs = kMetalUnifiedMsl,
        .tonemap_ps = kMetalUnifiedMsl,
        .ui_vs = kMetalUnifiedMsl,
        .ui_ps = kMetalUnifiedMsl,
        .combined_library = kMetalUnifiedMsl
    };
    return kSet;
}

const BackendEmbeddedShaderSet& wgpu_embedded_wgsl_shaders() noexcept {
    static const BackendEmbeddedShaderSet kSet{
        .shadow_vs = kWgpuShadowWgsl,
        .shadow_ps = {},
        .sky_vs = kWgpuSkyWgsl,
        .sky_ps = kWgpuSkyWgsl,
        .pbr_vs = kWgpuPbrWgsl,
        .pbr_ps = kWgpuPbrWgsl,
        .terrain_vs = kWgpuTerrainWgsl,
        .terrain_ps = kWgpuTerrainWgsl,
        .tonemap_vs = kWgpuTonemapWgsl,
        .tonemap_ps = kWgpuTonemapWgsl,
        .ui_vs = kWgpuUiWgsl,
        .ui_ps = kWgpuUiWgsl,
        .combined_library = {}
    };
    return kSet;
}

BackendFramePlan build_backend_frame_plan(
    RhiBackendKind backend,
    const ecs::World& world,
    const assets::AssetRegistry& assets,
    const RhiDeviceConfig& config,
    const RhiUiOverlayData* ui_overlay) {
    BackendFramePlan plan{};
    plan.backend = backend;
    plan.width = std::max<uint32_t>(1u, config.width);
    plan.height = std::max<uint32_t>(1u, config.height);
    plan.shadow_size = std::clamp(config.shadow_map_size, 256u, 2048u);

    // D3D12 & WebGPU both require 256-byte row alignment for texture->buffer copy readback
    const uint64_t raw_row = static_cast<uint64_t>(plan.width) * 4ULL;
    plan.readback_row_pitch_bytes = (raw_row + 255ULL) & ~255ULL;
    plan.readback_total_bytes = plan.readback_row_pitch_bytes * static_cast<uint64_t>(plan.height);

    uint32_t opaque_tris = 0u;
    uint32_t blend_tris = 0u;
    uint32_t shadow_draws = 0u;
    uint32_t shadow_tris = 0u;
    uint32_t terrain_tris = 0u;

    world.each<ecs::TransformComponent, ecs::MeshRendererComponent>(
        [&](ecs::Entity e, const ecs::TransformComponent&, const ecs::MeshRendererComponent& mr) {
            if (!mr.visible) return;
            const assets::MeshData* md = assets.get_mesh(mr.mesh_asset_id);
            if (!md || md->indices.empty()) return;
            ++plan.total_instances;
            const uint32_t tris = static_cast<uint32_t>(md->indices.size() / 3u);
            uint8_t alpha_mode = 0u;
            if (const auto* mc = world.get<ecs::MaterialComponent>(e)) {
                alpha_mode = mc->alpha_mode;
            }
            if (alpha_mode == static_cast<uint8_t>(ecs::AlphaMode::Blend)) {
                ++plan.blend_draws;
                blend_tris += tris;
            } else {
                ++plan.opaque_draws;
                opaque_tris += tris;
                if (mr.cast_shadows) {
                    ++shadow_draws;
                    shadow_tris += tris;
                }
            }
        });

    world.each<ecs::TransformComponent, ecs::TerrainComponent>(
        [&](ecs::Entity, const ecs::TransformComponent&, const ecs::TerrainComponent& tc) {
            if (!tc.visible) return;
            auto td = terrain::terrain_data_from_component(tc);
            if (!td || !td->is_valid()) return;
            ++plan.terrain_draws;
            terrain_tris += (td->width() - 1u) * (td->depth() - 1u) * 2u;
        });

    uint32_t ui_tris = 0u;
    if (ui_overlay != nullptr && !ui_overlay->commands.empty()) {
        for (const RhiUiDrawCmd& c : ui_overlay->commands) {
            if (c.index_count > 0u) {
                ++plan.ui_draws;
                ui_tris += c.index_count / 3u;
            }
        }
    }
    plan.total_triangles = opaque_tris + blend_tris + terrain_tris;

    // Declare frame resources
    plan.resources = {
        {"ShadowMap", RhiPixelFormat::D32_FLOAT, plan.shadow_size, plan.shadow_size, 1u, false,
         static_cast<uint64_t>(plan.shadow_size) * plan.shadow_size * 4ULL, BackendResourceState::Common},
        {"HdrColor", RhiPixelFormat::RGBA16_FLOAT, plan.width, plan.height, 1u, false,
         static_cast<uint64_t>(plan.width) * plan.height * 8ULL, BackendResourceState::Common},
        {"SceneDepth", RhiPixelFormat::D32_FLOAT, plan.width, plan.height, 1u, false,
         static_cast<uint64_t>(plan.width) * plan.height * 4ULL, BackendResourceState::Common},
        {"LdrColor", RhiPixelFormat::RGBA8_UNORM, plan.width, plan.height, 1u, false,
         static_cast<uint64_t>(plan.width) * plan.height * 4ULL, BackendResourceState::Common},
        {"ReadbackBuffer", RhiPixelFormat::RGBA8_UNORM, plan.width, plan.height, 1u, true,
         plan.readback_total_bytes, BackendResourceState::CopyDest}
    };

    std::unordered_map<std::string, BackendResourceState> cur_state;
    for (const auto& r : plan.resources) {
        cur_state[r.name] = r.initial_state;
    }

    auto add_barrier = [&](BackendPassPlan& pass, const std::string& rname, BackendResourceState target) {
        const BackendResourceState prev = cur_state[rname];
        if (prev != target) {
            pass.barriers_before.push_back(BackendTransitionPlan{
                rname, prev, target, to_d3d12_state(prev), to_d3d12_state(target)
            });
            cur_state[rname] = target;
        }
    };

    // Pass 1: Shadow
    {
        BackendPassPlan p{};
        p.name = "ShadowPass";
        p.pipeline_name = "shadow_pso";
        p.viewport_width = plan.shadow_size;
        p.viewport_height = plan.shadow_size;
        p.draw_count = shadow_draws;
        p.triangle_count = shadow_tris;
        p.writes = {"ShadowMap"};
        p.expected_cbv_count = 1u;
        add_barrier(p, "ShadowMap", BackendResourceState::DepthWrite);
        plan.passes.push_back(std::move(p));
    }

    // Pass 2: Sky
    {
        BackendPassPlan p{};
        p.name = "SkyPass";
        p.pipeline_name = "sky_pso";
        p.viewport_width = plan.width;
        p.viewport_height = plan.height;
        p.draw_count = 1u;
        p.triangle_count = 1u;
        p.writes = {"HdrColor"};
        p.expected_cbv_count = 1u;
        add_barrier(p, "HdrColor", BackendResourceState::RenderTarget);
        add_barrier(p, "SceneDepth", BackendResourceState::DepthWrite);
        plan.passes.push_back(std::move(p));
    }

    // Pass 3: Terrain (when present)
    if (plan.terrain_draws > 0u) {
        BackendPassPlan p{};
        p.name = "TerrainPass";
        p.pipeline_name = "terrain_pso";
        p.viewport_width = plan.width;
        p.viewport_height = plan.height;
        p.draw_count = plan.terrain_draws;
        p.triangle_count = terrain_tris;
        p.reads = {"ShadowMap"};
        p.writes = {"HdrColor", "SceneDepth"};
        p.expected_cbv_count = 2u;
        p.expected_srv_count = 1u;
        p.expected_sampler_count = 1u;
        add_barrier(p, "ShadowMap", BackendResourceState::ShaderRead);
        plan.passes.push_back(std::move(p));
    }

    // Pass 4: PBR Opaque
    {
        BackendPassPlan p{};
        p.name = "PbrOpaquePass";
        p.pipeline_name = "pbr_opaque_pso";
        p.viewport_width = plan.width;
        p.viewport_height = plan.height;
        p.draw_count = plan.opaque_draws;
        p.triangle_count = opaque_tris;
        p.reads = {"ShadowMap"};
        p.writes = {"HdrColor", "SceneDepth"};
        p.expected_cbv_count = 2u;
        p.expected_srv_count = 5u;
        p.expected_sampler_count = 2u;
        add_barrier(p, "ShadowMap", BackendResourceState::ShaderRead);
        plan.passes.push_back(std::move(p));
    }

    // Pass 5: PBR Blend (when present)
    if (plan.blend_draws > 0u) {
        BackendPassPlan p{};
        p.name = "PbrBlendPass";
        p.pipeline_name = "pbr_blend_pso";
        p.viewport_width = plan.width;
        p.viewport_height = plan.height;
        p.draw_count = plan.blend_draws;
        p.triangle_count = blend_tris;
        p.reads = {"ShadowMap", "SceneDepth"};
        p.writes = {"HdrColor"};
        p.expected_cbv_count = 2u;
        p.expected_srv_count = 5u;
        p.expected_sampler_count = 2u;
        add_barrier(p, "SceneDepth", BackendResourceState::DepthRead);
        plan.passes.push_back(std::move(p));
    }

    // Pass 6: Tonemap (HDR -> LDR)
    {
        BackendPassPlan p{};
        p.name = "TonemapPass";
        p.pipeline_name = "tonemap_pso";
        p.viewport_width = plan.width;
        p.viewport_height = plan.height;
        p.draw_count = 1u;
        p.triangle_count = 1u;
        p.reads = {"HdrColor"};
        p.writes = {"LdrColor"};
        p.expected_cbv_count = 1u;
        p.expected_srv_count = 1u;
        p.expected_sampler_count = 1u;
        add_barrier(p, "HdrColor", BackendResourceState::ShaderRead);
        add_barrier(p, "LdrColor", BackendResourceState::RenderTarget);
        plan.passes.push_back(std::move(p));
    }

    // Pass 7: Optional UI Overlay
    if (plan.ui_draws > 0u) {
        BackendPassPlan p{};
        p.name = "UiOverlayPass";
        p.pipeline_name = "ui_pso";
        p.viewport_width = plan.width;
        p.viewport_height = plan.height;
        p.draw_count = plan.ui_draws;
        p.triangle_count = ui_tris;
        p.writes = {"LdrColor"};
        p.expected_cbv_count = 1u;
        p.expected_srv_count = 1u;
        p.expected_sampler_count = 1u;
        plan.passes.push_back(std::move(p));
    }

    // Pass 8: Readback Copy (LDR -> ReadbackBuffer)
    {
        BackendPassPlan p{};
        p.name = "ReadbackCopyPass";
        p.pipeline_name = "copy_texture_to_buffer";
        p.viewport_width = plan.width;
        p.viewport_height = plan.height;
        p.reads = {"LdrColor"};
        p.writes = {"ReadbackBuffer"};
        add_barrier(p, "LdrColor", BackendResourceState::CopySource);
        plan.passes.push_back(std::move(p));
    }

    return plan;
}

Status validate_shader_source_structure(ShaderTargetLanguage target,
                                        std::string_view source,
                                        std::string_view label) {
    if (source.empty()) {
        return std::unexpected(make_error(ErrorCode::ValidationError,
                                          std::format("{}: empty shader source", label)));
    }
    int brace_depth = 0;
    int paren_depth = 0;
    int bracket_depth = 0;
    bool in_line_comment = false;
    bool in_block_comment = false;
    for (size_t i = 0u; i < source.size(); ++i) {
        const char c = source[i];
        const char next = (i + 1u < source.size()) ? source[i + 1u] : '\0';
        if (in_line_comment) {
            if (c == '\n') in_line_comment = false;
            continue;
        }
        if (in_block_comment) {
            if (c == '*' && next == '/') {
                in_block_comment = false;
                ++i;
            }
            continue;
        }
        if (c == '/' && next == '/') {
            in_line_comment = true;
            ++i;
            continue;
        }
        if (c == '/' && next == '*') {
            in_block_comment = true;
            ++i;
            continue;
        }
        if (c == '{') ++brace_depth;
        else if (c == '}') --brace_depth;
        else if (c == '(') ++paren_depth;
        else if (c == ')') --paren_depth;
        else if (c == '[') ++bracket_depth;
        else if (c == ']') --bracket_depth;
        if (brace_depth < 0 || paren_depth < 0 || bracket_depth < 0) {
            return std::unexpected(make_error(
                ErrorCode::ValidationError,
                std::format("{}: unbalanced closing delimiter at offset {}", label, i)));
        }
    }
    if (brace_depth != 0 || paren_depth != 0 || bracket_depth != 0) {
        return std::unexpected(make_error(
            ErrorCode::ValidationError,
            std::format("{}: unclosed delimiters (braces={}, parens={}, brackets={})",
                        label, brace_depth, paren_depth, bracket_depth)));
    }

    if (target == ShaderTargetLanguage::Glsl460) {
        if (source.find("#version 460") == std::string_view::npos) {
            return std::unexpected(make_error(ErrorCode::ValidationError,
                                              std::format("{}: GLSL 460 missing #version 460", label)));
        }
        if (source.find("void main()") == std::string_view::npos) {
            return std::unexpected(make_error(ErrorCode::ValidationError,
                                              std::format("{}: GLSL 460 missing void main()", label)));
        }
    } else if (target == ShaderTargetLanguage::HlslSm6) {
        if (source.find("VSMain") == std::string_view::npos &&
            source.find("PSMain") == std::string_view::npos &&
            source.find("main(") == std::string_view::npos) {
            return std::unexpected(make_error(ErrorCode::ValidationError,
                                              std::format("{}: HLSL SM 6.0 missing entry point", label)));
        }
    } else if (target == ShaderTargetLanguage::Msl23) {
        if (source.find("#include <metal_stdlib>") == std::string_view::npos) {
            return std::unexpected(make_error(ErrorCode::ValidationError,
                                              std::format("{}: MSL 2.3 missing #include <metal_stdlib>", label)));
        }
        if (source.find("vertex ") == std::string_view::npos &&
            source.find("fragment ") == std::string_view::npos &&
            source.find("kernel ") == std::string_view::npos) {
            return std::unexpected(make_error(ErrorCode::ValidationError,
                                              std::format("{}: MSL 2.3 missing stage qualifier", label)));
        }
    } else if (target == ShaderTargetLanguage::Wgsl) {
        if (source.find("@vertex") == std::string_view::npos &&
            source.find("@fragment") == std::string_view::npos &&
            source.find("@compute") == std::string_view::npos) {
            return std::unexpected(make_error(ErrorCode::ValidationError,
                                              std::format("{}: WGSL missing @vertex/@fragment/@compute", label)));
        }
        if (source.find("fn ") == std::string_view::npos) {
            return std::unexpected(make_error(ErrorCode::ValidationError,
                                              std::format("{}: WGSL missing fn declaration", label)));
        }
    }
    return {};
}

BackendValidationReport validate_backend_frame_plan(const BackendFramePlan& plan) {
    BackendValidationReport rep{};
    if (plan.width == 0u || plan.height == 0u) {
        rep.errors.push_back("Frame plan has zero viewport dimensions");
    }
    if ((plan.readback_row_pitch_bytes % 256ULL) != 0ULL ||
        plan.readback_row_pitch_bytes < static_cast<uint64_t>(plan.width) * 4ULL) {
        rep.errors.push_back("Readback row pitch is not 256-byte aligned");
    }

    std::unordered_map<std::string, BackendResourceState> state;
    std::unordered_map<std::string, bool> written;
    for (const BackendResourcePlan& r : plan.resources) {
        if (r.name.empty()) {
            rep.errors.push_back("Resource with empty name");
            continue;
        }
        state[r.name] = r.initial_state;
        written[r.name] = false;
        if (plan.backend == RhiBackendKind::Direct3D12 && to_dxgi_format(r.format) == D3d12DxgiFormat::Unknown) {
            rep.errors.push_back("Resource '" + r.name + "' has unmapped DXGI format");
        } else if (plan.backend == RhiBackendKind::Metal && to_mtl_pixel_format(r.format) == MtlPixelFormat::Invalid) {
            rep.errors.push_back("Resource '" + r.name + "' has unmapped MTLPixelFormat");
        } else if (plan.backend == RhiBackendKind::WebGPU && to_wgpu_texture_format(r.format) == WgpuTextureFormat::Undefined) {
            rep.errors.push_back("Resource '" + r.name + "' has unmapped WgpuTextureFormat");
        }
    }

    for (const BackendPassPlan& p : plan.passes) {
        ++rep.passes_validated;
        for (const BackendTransitionPlan& tr : p.barriers_before) {
            ++rep.transitions_validated;
            auto it = state.find(tr.resource_name);
            if (it == state.end()) {
                rep.errors.push_back("Pass '" + p.name + "' transitions unknown resource '" + tr.resource_name + "'");
                continue;
            }
            if (it->second != tr.before) {
                rep.errors.push_back("Pass '" + p.name + "' barrier mismatch on '" + tr.resource_name + "'");
            }
            if (tr.before == tr.after) {
                rep.errors.push_back("Pass '" + p.name + "' has redundant no-op barrier on '" + tr.resource_name + "'");
            }
            if (!is_valid_d3d12_transition({tr.d3d12_before, tr.d3d12_after})) {
                rep.errors.push_back("Pass '" + p.name + "' has invalid D3D12 transition on '" + tr.resource_name + "'");
            }
            it->second = tr.after;
        }

        for (const std::string& rd : p.reads) {
            if (!written[rd]) {
                rep.errors.push_back("Pass '" + p.name + "' reads '" + rd + "' before any pass wrote it");
            }
            const BackendResourceState cur = state[rd];
            const bool readable = (cur == BackendResourceState::ShaderRead ||
                                   cur == BackendResourceState::DepthRead ||
                                   cur == BackendResourceState::CopySource);
            if (!readable) {
                rep.errors.push_back("Pass '" + p.name + "' reads '" + rd + "' in non-readable state");
            }
        }
        for (const std::string& wr : p.writes) {
            const BackendResourceState cur = state[wr];
            const bool writable = (cur == BackendResourceState::RenderTarget ||
                                   cur == BackendResourceState::DepthWrite ||
                                   cur == BackendResourceState::CopyDest);
            if (!writable) {
                rep.errors.push_back("Pass '" + p.name + "' writes '" + wr + "' in non-writable state");
            }
            written[wr] = true;
        }
    }

    // Validate the real embedded shader set for the target backend
    if (plan.backend == RhiBackendKind::Direct3D12) {
        const auto& s = d3d12_embedded_hlsl_shaders();
        const std::array<std::pair<const char*, std::string_view>, 12> items = {{
            {"d3d12_shadow_vs", s.shadow_vs}, {"d3d12_shadow_ps", s.shadow_ps},
            {"d3d12_sky_vs", s.sky_vs}, {"d3d12_sky_ps", s.sky_ps},
            {"d3d12_pbr_vs", s.pbr_vs}, {"d3d12_pbr_ps", s.pbr_ps},
            {"d3d12_terrain_vs", s.terrain_vs}, {"d3d12_terrain_ps", s.terrain_ps},
            {"d3d12_tonemap_vs", s.tonemap_vs}, {"d3d12_tonemap_ps", s.tonemap_ps},
            {"d3d12_ui_vs", s.ui_vs}, {"d3d12_ui_ps", s.ui_ps}
        }};
        for (const auto& [name, src] : items) {
            ++rep.shaders_validated;
            if (auto st = validate_shader_source_structure(ShaderTargetLanguage::HlslSm6, src, name); !st) {
                rep.errors.push_back(st.error().message);
            }
        }
        // Verify PBR shader register declarations match D3D12 root sig slots (b0,b1,t0..t4,s0..s1)
        for (const char* req : {"register(b0", "register(b1", "register(t0", "register(t1", "register(t2",
                                "register(t3", "register(t4", "register(s0", "register(s1"}) {
            if (s.pbr_ps.find(req) == std::string_view::npos) {
                rep.errors.push_back(std::string("d3d12_pbr_ps missing ") + req);
            }
        }
    } else if (plan.backend == RhiBackendKind::Metal) {
        const auto& s = metal_embedded_msl_shaders();
        ++rep.shaders_validated;
        if (auto st = validate_shader_source_structure(ShaderTargetLanguage::Msl23, s.combined_library, "metal_unified_msl"); !st) {
            rep.errors.push_back(st.error().message);
        }
        for (const char* req : {"shadow_vs", "sky_vs", "sky_fs", "pbr_vs", "pbr_fs",
                                "terrain_vs", "terrain_fs", "tonemap_vs", "tonemap_fs", "ui_vs", "ui_fs",
                                "[[texture(0)]]", "[[texture(4)]]", "[[sampler(0)]]", "[[sampler(1)]]"}) {
            if (s.combined_library.find(req) == std::string_view::npos) {
                rep.errors.push_back(std::string("metal_unified_msl missing ") + req);
            }
        }
    } else if (plan.backend == RhiBackendKind::WebGPU) {
        const auto& s = wgpu_embedded_wgsl_shaders();
        const std::array<std::pair<const char*, std::string_view>, 6> items = {{
            {"wgpu_shadow", s.shadow_vs}, {"wgpu_sky", s.sky_vs},
            {"wgpu_pbr", s.pbr_vs}, {"wgpu_terrain", s.terrain_vs},
            {"wgpu_tonemap", s.tonemap_vs}, {"wgpu_ui", s.ui_vs}
        }};
        for (const auto& [name, src] : items) {
            ++rep.shaders_validated;
            if (auto st = validate_shader_source_structure(ShaderTargetLanguage::Wgsl, src, name); !st) {
                rep.errors.push_back(st.error().message);
            }
        }
        for (const char* req : {"@group(0) @binding(0)", "@group(0) @binding(1)",
                                "@group(1) @binding(0)", "@group(1) @binding(4)",
                                "@group(1) @binding(5)", "@group(1) @binding(6)"}) {
            if (s.pbr_ps.find(req) == std::string_view::npos) {
                rep.errors.push_back(std::string("wgpu_pbr missing ") + req);
            }
        }
    }

    rep.valid = rep.errors.empty();
    return rep;
}

} // namespace stratum::rhi
