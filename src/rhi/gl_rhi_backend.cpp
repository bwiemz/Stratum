#include "stratum/rhi/gl_rhi_backend.hpp"
#include "stratum/rhi/shader_cache.hpp"
#include "stratum/assets/mesh.hpp"
#include "stratum/assets/texture_compress.hpp"
#include "stratum/core/hash.hpp"
#include "stratum/core/log.hpp"
#include "stratum/core/memory.hpp"
#include "stratum/ecs/components.hpp"
#include "stratum/terrain/foliage.hpp"
#include "stratum/terrain/terrain_data.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstring>
#include <format>
#include <string>
#include <unordered_set>

namespace stratum::rhi {

namespace {

// std140 UBO shared across Sky, PBR, and Terrain programs (binding = 0).
// Every field is mat4 / vec4 / ivec4 so C++ layout matches GLSL std140 exactly.
struct alignas(16) GlSceneUbo {
    float view_proj[16]{};            // 0
    float light_vp[3][16]{};          // 64, 128, 192
    float cam_pos_near[4]{};          // 256: xyz = cam_pos, w = near_z
    float cam_fwd_aspect[4]{};        // 272: xyz = cam_fwd, w = aspect
    float cam_right_tan[4]{};         // 288: xyz = cam_right, w = tan(fov_y * 0.5)
    float cam_up_far[4]{};            // 304: xyz = cam_up_ortho, w = far_z
    float sun_dir_int[4]{};           // 320: xyz = sun_dir, w = intensity
    float sun_color_bias[4]{};        // 336: rgb = sun_color, w = shadow_bias
    float ambient_inv_res[4]{};       // 352: rgb = ambient_color, w = shadow_inv_res
    float fog_color_density[4]{};     // 368: rgb = fog_color, w = fog_density
    float fog_params[4]{};            // 384: x = height_falloff, y = start, z = 0, w = 0
    float sky_zenith_atmo[4]{};       // 400: rgb = sky_zenith, w = enable_atmosphere ? 1 : 0
    float sky_horizon_sun[4]{};       // 416: rgb = sky_horizon, w = sun_illuminance_scale
    int32_t counts_flags[4]{};        // 432: x = point_count, y = spot_count, z = debug_view_mode, w = sun_cast_shadows
    float point_pos_range[16][4]{};   // 448
    float point_col_int[16][4]{};     // 704
    float spot_pos_range[8][4]{};     // 960
    float spot_dir_inner[8][4]{};     // 1088
    float spot_col_outer[8][4]{};     // 1216
    float spot_int_pad[8][4]{};       // 1344: x = intensity
};
static_assert(sizeof(GlSceneUbo) == 1472u);

constexpr const char* kSceneUboDecl = R"GLSL(
layout(std140) uniform SceneBlock {
    mat4 u_view_proj;
    mat4 u_light_vp[3];
    vec4 u_cam_pos_near;
    vec4 u_cam_fwd_aspect;
    vec4 u_cam_right_tan;
    vec4 u_cam_up_far;
    vec4 u_sun_dir_int;
    vec4 u_sun_color_bias;
    vec4 u_ambient_inv_res;
    vec4 u_fog_color_density;
    vec4 u_fog_params;
    vec4 u_sky_zenith_atmo;
    vec4 u_sky_horizon_sun;
    ivec4 u_counts_flags;
    vec4 u_point_pos_range[16];
    vec4 u_point_col_int[16];
    vec4 u_spot_pos_range[8];
    vec4 u_spot_dir_inner[8];
    vec4 u_spot_col_outer[8];
    vec4 u_spot_int_pad[8];
};
)GLSL";

constexpr const char* kShadowVertGlsl = R"GLSL(#version 460 core
layout(location = 0) in vec3 in_pos;
uniform mat4 u_light_mvp;
void main() {
    gl_Position = u_light_mvp * vec4(in_pos, 1.0);
}
)GLSL";

constexpr const char* kShadowFragGlsl = R"GLSL(#version 460 core
void main() {
}
)GLSL";

constexpr const char* kSkyVertGlsl = R"GLSL(#version 460 core
out vec2 v_uv;
void main() {
    vec2 pos = vec2((gl_VertexID == 1) ? 3.0 : -1.0, (gl_VertexID == 2) ? 3.0 : -1.0);
    v_uv = pos * 0.5 + 0.5;
    gl_Position = vec4(pos, 0.9999, 1.0);
}
)GLSL";

std::string build_sky_frag_glsl() {
    std::string s = "#version 460 core\nin vec2 v_uv;\nout vec4 out_hdr;\n";
    s += kSceneUboDecl;
    s += R"GLSL(
void main() {
    if (u_sky_zenith_atmo.w <= 0.5) {
        // Legacy studio / fog gradient preserving Rank 4 visual goldens bit-for-bit
        float t = clamp((1.0 - v_uv.y) * 1.35, 0.0, 1.0);
        vec3 col = mix(u_sky_zenith_atmo.rgb, u_sky_horizon_sun.rgb, t);
        out_hdr = vec4(col, 1.0);
        return;
    }

    // Analytical Rayleigh + Mie sky dome + crisp solar disk
    vec2 ndc = v_uv * 2.0 - 1.0;
    float tan_half = u_cam_right_tan.w;
    float aspect = u_cam_fwd_aspect.w;
    vec3 rd = normalize(u_cam_fwd_aspect.xyz
                        + u_cam_right_tan.xyz * (ndc.x * tan_half * aspect)
                        + u_cam_up_far.xyz * (ndc.y * tan_half));
    vec3 sun_l = normalize(-u_sun_dir_int.xyz);

    float elev = clamp(rd.y, 0.0, 1.0);
    float sun_elev = clamp(sun_l.y, -0.2, 1.0);
    vec3 zenith_col = mix(vec3(0.06, 0.14, 0.34), vec3(0.11, 0.32, 0.78), clamp(sun_elev * 1.6 + 0.25, 0.0, 1.0));
    vec3 horizon_col = mix(vec3(0.86, 0.44, 0.24), vec3(0.58, 0.76, 0.96), clamp(sun_elev * 1.8 + 0.15, 0.0, 1.0));
    float rayleigh_t = pow(1.0 - elev, 3.2);
    vec3 sky = mix(zenith_col, horizon_col, rayleigh_t);

    // Henyey-Greenstein Mie forward halo around the sun
    float cos_theta = clamp(dot(rd, sun_l), -1.0, 1.0);
    const float g = 0.76;
    float g2 = g * g;
    float denom = max(1.0 + g2 - 2.0 * g * cos_theta, 0.02);
    float mie_phase = (1.0 - g2) / (4.0 * 3.14159265 * pow(denom, 1.5));
    vec3 sun_tint = u_sun_color_bias.rgb;
    sky += sun_tint * (mie_phase * 0.18 * u_sky_horizon_sun.w);

    // Crisp solar disk above horizon
    float disk = smoothstep(0.9991, 0.99975, cos_theta);
    sky += sun_tint * (disk * 14.0 * u_sky_horizon_sun.w) * smoothstep(-0.02, 0.03, rd.y);

    // Ground hemisphere bounce below horizon
    if (rd.y < 0.0) {
        vec3 ground = mix(horizon_col * 0.45, vec3(0.07, 0.08, 0.10), clamp(-rd.y * 4.0, 0.0, 1.0));
        sky = mix(sky, ground, smoothstep(0.0, -0.06, rd.y));
    }

    out_hdr = vec4(sky, 1.0);
}
)GLSL";
    return s;
}

std::string build_pbr_vert_glsl() {
    std::string s = R"GLSL(#version 460 core
layout(location = 0) in vec3 in_pos;
layout(location = 1) in uint in_normal_oct;
layout(location = 2) in uint in_tangent_oct;
layout(location = 3) in uint in_uv_packed;

out vec3 v_world_pos;
out vec3 v_world_normal;
out vec3 v_world_tangent;
out vec2 v_uv;
)GLSL";
    s += kSceneUboDecl;
    s += R"GLSL(
uniform mat4 u_model;
uniform mat3 u_normal_mat;

vec2 stratum_unpack_snorm2x16(uint p) {
#if __VERSION__ >= 420
    return unpackSnorm2x16(p);
#else
    int x = int(p & 0xFFFFu);
    int y = int((p >> 16u) & 0xFFFFu);
    if (x >= 32768) x -= 65536;
    if (y >= 32768) y -= 65536;
    return clamp(vec2(float(x), float(y)) / 32767.0, -1.0, 1.0);
#endif
}

float stratum_half_bits_to_float(uint h) {
    uint s = (h & 0x8000u) << 16u;
    uint e = (h >> 10u) & 0x1Fu;
    uint m = h & 0x3FFu;
    if (e == 0u) {
        if (m == 0u) return uintBitsToFloat(s);
        float f = float(m) * exp2(-24.0);
        return (s != 0u) ? -f : f;
    }
    if (e == 31u) {
        return uintBitsToFloat(s | 0x7F800000u | (m << 13u));
    }
    return uintBitsToFloat(s | ((e + 112u) << 23u) | (m << 13u));
}

vec2 stratum_unpack_half2x16(uint p) {
#if __VERSION__ >= 420
    return unpackHalf2x16(p);
#else
    return vec2(stratum_half_bits_to_float(p & 0xFFFFu),
                stratum_half_bits_to_float((p >> 16u) & 0xFFFFu));
#endif
}

vec3 decode_oct_snorm16x2(uint packed_val) {
    vec2 e = stratum_unpack_snorm2x16(packed_val);
    vec3 v = vec3(e.x, e.y, 1.0 - abs(e.x) - abs(e.y));
    if (v.z < 0.0) {
        vec2 s = vec2(v.x >= 0.0 ? 1.0 : -1.0, v.y >= 0.0 ? 1.0 : -1.0);
        v.xy = (1.0 - abs(v.yx)) * s;
    }
    return normalize(v);
}

void main() {
    vec4 wp = u_model * vec4(in_pos, 1.0);
    v_world_pos = wp.xyz;
    v_world_normal = normalize(u_normal_mat * decode_oct_snorm16x2(in_normal_oct));
    vec3 lt = decode_oct_snorm16x2(in_tangent_oct);
    vec3 wt = mat3(u_model) * lt;
    float tl = length(wt);
    v_world_tangent = (tl > 1e-5) ? (wt / tl) : vec3(1.0, 0.0, 0.0);
    v_uv = stratum_unpack_half2x16(in_uv_packed);
    gl_Position = u_view_proj * wp;
}
)GLSL";
    return s;
}

std::string build_pbr_frag_glsl() {
    std::string s = R"GLSL(#version 460 core
in vec3 v_world_pos;
in vec3 v_world_normal;
in vec3 v_world_tangent;
in vec2 v_uv;
out vec4 out_hdr;
)GLSL";
    s += kSceneUboDecl;
    s += R"GLSL(
uniform vec4 u_base_color;
uniform vec4 u_pbr_params;     // x=metallic, y=roughness, z=emissive, w=alpha_cutoff
uniform vec4 u_emissive_color; // rgb=custom emissive color, w=1 if custom non-zero
uniform ivec4 u_tex_flags;     // x=albedo, y=normal, z=orm, w=emissive
uniform int u_alpha_mode;      // 0=Opaque, 1=Mask, 2=Blend

uniform sampler2D u_albedo_tex;
uniform sampler2DArray u_csm_shadow_map;
uniform sampler2D u_normal_tex;
uniform sampler2D u_orm_tex;
uniform sampler2D u_emissive_tex;

const float PI = 3.14159265359;

float dist_ggx(vec3 N, vec3 H, float r) {
    float a = r * r;
    float a2 = a * a;
    float ndoth = max(dot(N, H), 0.0);
    float d = ndoth * ndoth * (a2 - 1.0) + 1.0;
    return a2 / max(PI * d * d, 1e-5);
}

float geom_schlick(float ndotx, float r) {
    float k = ((r + 1.0) * (r + 1.0)) * 0.125;
    return ndotx / max(ndotx * (1.0 - k) + k, 1e-5);
}

vec3 fresnel_schlick(float cos_t, vec3 F0) {
    return F0 + (1.0 - F0) * pow(clamp(1.0 - cos_t, 0.0, 1.0), 5.0);
}

vec3 eval_direct(vec3 N, vec3 V, vec3 L, vec3 albedo, float metallic, float rough, vec3 radiance) {
    float ndotl = max(dot(N, L), 0.0);
    if (ndotl <= 0.0) return vec3(0.0);
    float ndotv = max(dot(N, V), 1e-4);
    vec3 H = normalize(V + L);
    vec3 F0 = mix(vec3(0.04), albedo, metallic);
    float D = dist_ggx(N, H, rough);
    float G = geom_schlick(ndotv, rough) * geom_schlick(ndotl, rough);
    vec3 F = fresnel_schlick(max(dot(H, V), 0.0), F0);
    vec3 spec = (D * G * F) / max(4.0 * ndotv * ndotl, 0.001);
    vec3 kD = (vec3(1.0) - F) * (1.0 - metallic);
    return (kD * albedo / PI + spec) * radiance * ndotl;
}

float sample_csm_shadow(vec3 wp, vec3 N, vec3 L) {
    if (u_counts_flags.w == 0) return 1.0;
    float inv_res = u_ambient_inv_res.w;
    float base_bias = u_sun_color_bias.w;
    const vec2 offs[4] = vec2[4](
        vec2(-0.5, -0.5), vec2(0.5, -0.5), vec2(-0.5, 0.5), vec2(0.5, 0.5)
    );

    for (int c = 0; c < 3; ++c) {
        vec4 lc = u_light_vp[c] * vec4(wp, 1.0);
        if (lc.w <= 0.0) continue;
        vec3 p = (lc.xyz / lc.w) * 0.5 + 0.5;
        if (p.x >= 0.0 && p.x <= 1.0 && p.y >= 0.0 && p.y <= 1.0 && p.z >= 0.0 && p.z <= 1.0) {
            float c_scale = (c == 0) ? 1.0 : ((c == 1) ? 1.5 : 2.25);
            float bias = max(base_bias * c_scale * (1.0 - max(dot(N, L), 0.0)) * 1.5,
                             base_bias * c_scale * 0.35);
            float vis = 0.0;
            for (int i = 0; i < 4; ++i) {
                float d = texture(u_csm_shadow_map, vec3(p.xy + offs[i] * inv_res, float(c))).r;
                vis += (p.z - bias <= d) ? 1.0 : 0.0;
            }
            return vis * 0.25;
        }
    }
    return 1.0;
}

void main() {
    vec4 tex_col = (u_tex_flags.x != 0) ? texture(u_albedo_tex, v_uv) : vec4(1.0);
    float alpha = u_base_color.a * tex_col.a;
    if (u_alpha_mode == 1 && alpha < u_pbr_params.w) {
        discard;
    }

    vec3 albedo = u_base_color.rgb * tex_col.rgb;
    float metallic = clamp(u_pbr_params.x, 0.0, 1.0);
    float rough = clamp(u_pbr_params.y, 0.045, 1.0);
    float ao = 1.0;

    if (u_tex_flags.z != 0) {
        vec3 orm = texture(u_orm_tex, v_uv).rgb;
        ao = clamp(orm.r, 0.0, 1.0);
        rough = clamp(rough * orm.g, 0.045, 1.0);
        metallic = clamp(max(metallic, orm.b), 0.0, 1.0);
    }

    vec3 N = normalize(v_world_normal);
    if (!gl_FrontFacing) N = -N;

    if (u_tex_flags.y != 0) {
        vec3 T = v_world_tangent - N * dot(N, v_world_tangent);
        float tlen = length(T);
        if (tlen > 1e-4) {
            T /= tlen;
        } else {
            vec3 up_v = (abs(N.y) < 0.99) ? vec3(0.0, 1.0, 0.0) : vec3(1.0, 0.0, 0.0);
            T = normalize(cross(up_v, N));
        }
        vec3 B = cross(N, T);
        vec3 n_raw = texture(u_normal_tex, v_uv).xyz;
        vec2 n_xy = n_raw.xy * 2.0 - 1.0;
        float n_z = (n_raw.z <= 0.001)
            ? sqrt(max(0.0, 1.0 - dot(n_xy, n_xy)))
            : (n_raw.z * 2.0 - 1.0);
        N = normalize(T * n_xy.x + B * n_xy.y + N * n_z);
    }

    int debug_mode = u_counts_flags.z;
    if (debug_mode != 0) {
        vec3 dbg = vec3(1.0);
        if (debug_mode == 1) {
            vec3 g = abs(fract(v_world_pos * 2.0 - 0.5) - 0.5) / max(fwidth(v_world_pos * 2.0), vec3(1e-4));
            float line = 1.0 - clamp(min(min(g.x, g.y), g.z), 0.0, 1.0);
            dbg = mix(vec3(0.08, 0.11, 0.16), vec3(0.24, 0.92, 1.0), line);
        } else if (debug_mode == 2) {
            dbg = N * 0.5 + 0.5;
        } else if (debug_mode == 3) {
            dbg = vec3(rough);
        } else if (debug_mode == 4) {
            dbg = mix(vec3(0.06, 0.09, 0.16), vec3(1.0, 0.92, 0.58), metallic);
        } else if (debug_mode == 5) {
            dbg = pow(clamp(albedo, vec3(0.0), vec3(1.0)), vec3(1.0 / 2.2));
        } else if (debug_mode == 6) {
            float vz = max(length(u_cam_pos_near.xyz - v_world_pos), 0.1);
            float d = clamp(1.0 - log2(vz / 0.1) / log2(200.0 / 0.1), 0.0, 1.0);
            dbg = vec3(d);
        } else if (debug_mode == 12) {
            float r_val = clamp(max((u_alpha_mode != 0 ? 0.80 : 0.0), (rough < 0.20 ? 0.35 : 0.0)), 0.0, 1.0);
            dbg = mix(vec3(0.05, 0.14, 0.34), vec3(0.98, 0.30, 0.10), r_val);
        } else if (debug_mode == 11) {
            float t = clamp(0.32 + (u_tex_flags.x != 0 ? 0.08 : 0.0)
                            + (u_tex_flags.y != 0 ? 0.06 : 0.0)
                            + (u_tex_flags.z != 0 ? 0.05 : 0.0)
                            + float(u_counts_flags.x + u_counts_flags.y) * 0.05
                            + (u_alpha_mode == 1 ? 0.08 : 0.0), 0.0, 1.0);
            vec3 c0 = vec3(0.06, 0.22, 0.88);
            vec3 c1 = vec3(0.04, 0.78, 0.86);
            vec3 c2 = vec3(0.18, 0.86, 0.28);
            vec3 c3 = vec3(0.98, 0.88, 0.14);
            vec3 c4 = vec3(0.98, 0.24, 0.08);
            vec3 c5 = vec3(1.00, 0.96, 0.94);
            vec3 heat = c5;
            if (t < 0.20)      heat = mix(c0, c1, t / 0.20);
            else if (t < 0.42) heat = mix(c1, c2, (t - 0.20) / 0.22);
            else if (t < 0.65) heat = mix(c2, c3, (t - 0.42) / 0.23);
            else if (t < 0.86) heat = mix(c3, c4, (t - 0.65) / 0.21);
            else               heat = mix(c4, c5, (t - 0.86) / 0.14);
            vec3 L_dbg = normalize(-u_sun_dir_int.xyz);
            dbg = heat * (0.82 + 0.18 * max(dot(N, L_dbg), 0.15));
        } else {
            dbg = N * 0.5 + 0.5;
        }
        out_hdr = vec4(dbg, alpha);
        return;
    }

    vec3 V = normalize(u_cam_pos_near.xyz - v_world_pos);
    vec3 L = normalize(-u_sun_dir_int.xyz);

    float shadow = sample_csm_shadow(v_world_pos, N, L);
    vec3 color = eval_direct(N, V, L, albedo, metallic, rough, u_sun_color_bias.rgb * u_sun_dir_int.w) * shadow;

    int pt_count = u_counts_flags.x;
    for (int i = 0; i < pt_count; ++i) {
        vec3 to_l = u_point_pos_range[i].xyz - v_world_pos;
        float d2 = dot(to_l, to_l);
        float rng = u_point_pos_range[i].w;
        float r2 = rng * rng;
        if (d2 < r2 && d2 > 1e-6) {
            float dist = sqrt(d2);
            float ratio = d2 / r2;
            float win = max(0.0, 1.0 - ratio * ratio);
            float atten = (win * win) / (d2 + 1.0);
            color += eval_direct(N, V, to_l / dist, albedo, metallic, rough,
                                 u_point_col_int[i].rgb * (u_point_col_int[i].w * atten));
        }
    }

    int sp_count = u_counts_flags.y;
    for (int i = 0; i < sp_count; ++i) {
        vec3 to_l = u_spot_pos_range[i].xyz - v_world_pos;
        float d2 = dot(to_l, to_l);
        float rng = u_spot_pos_range[i].w;
        float r2 = rng * rng;
        if (d2 < r2 && d2 > 1e-6) {
            float dist = sqrt(d2);
            vec3 sl = to_l / dist;
            float cos_a = dot(-sl, u_spot_dir_inner[i].xyz);
            float outer_c = u_spot_col_outer[i].w;
            float inner_c = u_spot_dir_inner[i].w;
            if (cos_a > outer_c) {
                float cone = clamp((cos_a - outer_c) / max(inner_c - outer_c, 1e-4), 0.0, 1.0);
                float ratio = d2 / r2;
                float win = max(0.0, 1.0 - ratio * ratio);
                float atten = (win * win * cone * cone) / (d2 + 1.0);
                color += eval_direct(N, V, sl, albedo, metallic, rough,
                                     u_spot_col_outer[i].rgb * (u_spot_int_pad[i].x * atten));
            }
        }
    }

    float hemi = 0.5 * N.y + 0.5;
    vec3 amb = mix(u_ambient_inv_res.rgb * 0.45, u_ambient_inv_res.rgb * 1.45, hemi)
             * albedo * (1.0 - metallic * 0.5) * ao;

    vec3 emissive_term = vec3(0.0);
    if (u_tex_flags.w != 0) {
        emissive_term = texture(u_emissive_tex, v_uv).rgb * max(u_pbr_params.z, 1.0)
                      + albedo * u_pbr_params.z;
    } else if (u_emissive_color.w > 0.5) {
        emissive_term = u_emissive_color.rgb * u_pbr_params.z;
    } else {
        emissive_term = albedo * u_pbr_params.z;
    }
    color += amb + emissive_term;

    if (u_fog_color_density.w > 0.0) {
        float cam_dist = length(v_world_pos - u_cam_pos_near.xyz);
        float fdist = max(0.0, cam_dist - u_fog_params.y);
        float hf = exp(-max(0.0, v_world_pos.y) * u_fog_params.x);
        float fog_t = 1.0 - exp(-fdist * u_fog_color_density.w * 0.45 * hf);
        color = mix(color, u_fog_color_density.rgb, clamp(fog_t, 0.0, 0.85));
    }

    out_hdr = vec4(color, alpha);
}
)GLSL";
    return s;
}

std::string build_terrain_vert_glsl() {
    std::string s = R"GLSL(#version 460 core
layout(location = 0) in vec3 in_pos;
layout(location = 1) in vec3 in_normal;
layout(location = 2) in vec3 in_albedo;
layout(location = 3) in vec2 in_rm;

out vec3 v_world_pos;
out vec3 v_world_normal;
out vec3 v_albedo;
out vec2 v_rm;
)GLSL";
    s += kSceneUboDecl;
    s += R"GLSL(
uniform vec3 u_offset;

void main() {
    vec3 wp = in_pos + u_offset;
    v_world_pos = wp;
    v_world_normal = normalize(in_normal);
    v_albedo = in_albedo;
    v_rm = in_rm;
    gl_Position = u_view_proj * vec4(wp, 1.0);
}
)GLSL";
    return s;
}

std::string build_terrain_frag_glsl() {
    std::string s = R"GLSL(#version 460 core
in vec3 v_world_pos;
in vec3 v_world_normal;
in vec3 v_albedo;
in vec2 v_rm;
out vec4 out_hdr;
)GLSL";
    s += kSceneUboDecl;
    s += R"GLSL(
uniform sampler2DArray u_csm_shadow_map;

const float PI = 3.14159265359;

void main() {
    vec3 N = normalize(v_world_normal);
    int debug_mode = u_counts_flags.z;
    if (debug_mode != 0) {
        vec3 dbg = vec3(1.0);
        if (debug_mode == 2) {
            dbg = N * 0.5 + 0.5;
        } else if (debug_mode == 3) {
            dbg = vec3(v_rm.x);
        } else if (debug_mode == 4) {
            dbg = mix(vec3(0.06, 0.09, 0.16), vec3(1.0, 0.92, 0.58), v_rm.y);
        } else if (debug_mode == 5) {
            dbg = pow(clamp(v_albedo, vec3(0.0), vec3(1.0)), vec3(1.0 / 2.2));
        } else if (debug_mode == 12) {
            dbg = vec3(0.05, 0.14, 0.34);
        } else if (debug_mode == 11) {
            float t = 0.44;
            vec3 c2 = vec3(0.18, 0.86, 0.28);
            vec3 c3 = vec3(0.98, 0.88, 0.14);
            vec3 heat = mix(c2, c3, (t - 0.42) / 0.23);
            vec3 L_dbg = normalize(-u_sun_dir_int.xyz);
            dbg = heat * (0.82 + 0.18 * max(dot(N, L_dbg), 0.15));
        } else {
            dbg = N * 0.5 + 0.5;
        }
        out_hdr = vec4(dbg, 1.0);
        return;
    }
    vec3 L = normalize(-u_sun_dir_int.xyz);
    float ndotl = max(dot(N, L), 0.0);

    float shadow = 1.0;
    if (u_counts_flags.w != 0) {
        for (int c = 0; c < 3; ++c) {
            vec4 lc = u_light_vp[c] * vec4(v_world_pos, 1.0);
            if (lc.w <= 0.0) continue;
            vec3 p = (lc.xyz / lc.w) * 0.5 + 0.5;
            if (p.x >= 0.0 && p.x <= 1.0 && p.y >= 0.0 && p.y <= 1.0 && p.z >= 0.0 && p.z <= 1.0) {
                float c_scale = (c == 0) ? 1.0 : ((c == 1) ? 1.5 : 2.25);
                float bias = max(u_sun_color_bias.w * c_scale * (1.0 - ndotl) * 1.5,
                                 u_sun_color_bias.w * c_scale * 0.35);
                float d = texture(u_csm_shadow_map, vec3(p.xy, float(c))).r;
                shadow = (p.z - bias <= d) ? 1.0 : 0.0;
                break;
            }
        }
    }

    vec3 direct = (v_albedo / PI) * (u_sun_color_bias.rgb * u_sun_dir_int.w) * ndotl * shadow;
    float hemi = 0.5 * N.y + 0.5;
    vec3 amb = mix(u_ambient_inv_res.rgb * 0.45, u_ambient_inv_res.rgb * 1.45, hemi) * v_albedo;
    vec3 color = amb + direct;

    if (u_fog_color_density.w > 0.0) {
        float cam_dist = length(v_world_pos - u_cam_pos_near.xyz);
        float fdist = max(0.0, cam_dist - u_fog_params.y);
        float hf = exp(-max(0.0, v_world_pos.y) * u_fog_params.x);
        float fog_t = 1.0 - exp(-fdist * u_fog_color_density.w * 0.45 * hf);
        color = mix(color, u_fog_color_density.rgb, clamp(fog_t, 0.0, 0.85));
    }

    out_hdr = vec4(color, 1.0);
}
)GLSL";
    return s;
}

constexpr const char* kTonemapVertGlsl = R"GLSL(#version 460 core
out vec2 v_uv;
void main() {
    vec2 pos = vec2((gl_VertexID == 1) ? 3.0 : -1.0, (gl_VertexID == 2) ? 3.0 : -1.0);
    v_uv = pos * 0.5 + 0.5;
    gl_Position = vec4(pos, 0.0, 1.0);
}
)GLSL";

constexpr const char* kBloomDownFragGlsl = R"GLSL(#version 460 core
in vec2 v_uv;
out vec4 out_col;

uniform sampler2D u_src_tex;
uniform vec2 u_texel_size;
uniform float u_threshold;

void main() {
    vec2 o = u_texel_size;
    vec3 c0 = texture(u_src_tex, v_uv).rgb;
    vec3 c1 = texture(u_src_tex, v_uv + vec2(-o.x, -o.y)).rgb;
    vec3 c2 = texture(u_src_tex, v_uv + vec2( o.x, -o.y)).rgb;
    vec3 c3 = texture(u_src_tex, v_uv + vec2(-o.x,  o.y)).rgb;
    vec3 c4 = texture(u_src_tex, v_uv + vec2( o.x,  o.y)).rgb;
    vec3 avg = c0 * 0.4 + (c1 + c2 + c3 + c4) * 0.15;
    if (u_threshold > 0.0) {
        float lum = max(max(avg.r, avg.g), avg.b);
        float knee = u_threshold * 0.5;
        float soft = clamp(lum - u_threshold + knee, 0.0, 2.0 * knee);
        soft = (soft * soft) / max(4.0 * knee, 1e-4);
        float contrib = max(soft, lum - u_threshold) / max(lum, 1e-4);
        avg *= max(contrib, 0.0);
    }
    out_col = vec4(min(avg, vec3(32.0)), 1.0);
}
)GLSL";

constexpr const char* kBloomUpFragGlsl = R"GLSL(#version 460 core
in vec2 v_uv;
out vec4 out_col;

uniform sampler2D u_src_tex;
uniform vec2 u_texel_size;

void main() {
    vec2 o = u_texel_size * 1.25;
    vec3 acc = texture(u_src_tex, v_uv).rgb * 4.0;
    acc += (texture(u_src_tex, v_uv + vec2(-o.x, 0.0)).rgb +
            texture(u_src_tex, v_uv + vec2( o.x, 0.0)).rgb +
            texture(u_src_tex, v_uv + vec2(0.0, -o.y)).rgb +
            texture(u_src_tex, v_uv + vec2(0.0,  o.y)).rgb) * 2.0;
    acc += texture(u_src_tex, v_uv + vec2(-o.x, -o.y)).rgb +
           texture(u_src_tex, v_uv + vec2( o.x, -o.y)).rgb +
           texture(u_src_tex, v_uv + vec2(-o.x,  o.y)).rgb +
           texture(u_src_tex, v_uv + vec2( o.x,  o.y)).rgb;
    out_col = vec4(acc * (1.0 / 16.0), 1.0);
}
)GLSL";

constexpr const char* kTonemapFragGlsl = R"GLSL(#version 460 core
in vec2 v_uv;
out vec4 out_ldr;

uniform sampler2D u_hdr_tex;
uniform sampler2D u_depth_tex;
uniform sampler2D u_bloom_tex;
uniform float u_exposure;
uniform float u_bloom_intensity;
uniform int u_debug_view_mode;
uniform vec4 u_dof_params; // x=focus_dist, y=aperture (0=off), z=focal_mm, w=letterbox_aspect (0=off)
uniform vec4 u_fade_rgba;  // rgb=fade color, a=opacity
uniform vec4 u_cine_misc;  // x=near_z, y=far_z, z=width, w=height

vec3 aces_filmic(vec3 x) {
    const float a = 2.51;
    const float b = 0.03;
    const float c = 2.43;
    const float d = 0.59;
    const float e = 0.14;
    return clamp((x * (a * x + b)) / (x * (c * x + d) + e), 0.0, 1.0);
}

vec3 linear_to_srgb(vec3 c) {
    vec3 lo = c * 12.92;
    vec3 hi = 1.055 * pow(max(c, vec3(0.0)), vec3(1.0 / 2.4)) - 0.055;
    return mix(lo, hi, step(vec3(0.0031308), c));
}

float linear_depth(float d) {
    float n = max(u_cine_misc.x, 0.01);
    float f = max(u_cine_misc.y, n + 1.0);
    if (d >= 0.99999) return f;
    float z = d * 2.0 - 1.0;
    return (2.0 * n * f) / max(f + n - z * (f - n), 1e-4);
}

void main() {
    vec3 hdr = texture(u_hdr_tex, v_uv).rgb;
    if (u_debug_view_mode != 0) {
        out_ldr = vec4(clamp(hdr, 0.0, 1.0), 1.0);
        return;
    }
    if (u_bloom_intensity > 0.0) {
        hdr += texture(u_bloom_tex, v_uv).rgb * u_bloom_intensity;
    }
    if (u_dof_params.y > 0.0) {
        float dist = linear_depth(texture(u_depth_tex, v_uv).r);
        float focus = max(u_dof_params.x, 0.1);
        float focal_m = clamp(u_dof_params.z, 10.0, 300.0) * 0.001;
        float coc = clamp(abs(dist - focus) / max(dist, 0.1) * (focal_m * clamp(u_dof_params.y, 0.0, 32.0)) * 22.0, 0.0, 1.0);
        if (coc > 0.015) {
            vec2 texel = 1.0 / max(u_cine_misc.zw, vec2(1.0));
            float rad_px = 10.0 * coc * (u_cine_misc.w / 720.0);
            vec3 acc = hdr;
            float wsum = 1.0;
            for (int i = 0; i < 12; ++i) {
                float r = sqrt((float(i) + 0.5) / 12.0) * rad_px;
                float a = float(i) * 2.39996323;
                vec2 suv = clamp(v_uv + vec2(cos(a), sin(a)) * r * texel, vec2(0.001), vec2(0.999));
                acc += texture(u_hdr_tex, suv).rgb;
                wsum += 1.0;
            }
            hdr = mix(hdr, acc / wsum, smoothstep(0.015, 0.22, coc));
        }
    }
    vec3 mapped = aces_filmic(hdr * max(u_exposure, 0.01));
    vec3 srgb = linear_to_srgb(mapped);
    if (u_fade_rgba.a > 0.0) {
        srgb = mix(srgb, clamp(u_fade_rgba.rgb, 0.0, 1.0), clamp(u_fade_rgba.a, 0.0, 1.0));
    }
    if (u_dof_params.w > 0.0) {
        float cur_aspect = u_cine_misc.z / max(u_cine_misc.w, 1.0);
        if (u_dof_params.w > cur_aspect + 1e-4) {
            float bar = 0.5 * (1.0 - cur_aspect / u_dof_params.w);
            if (v_uv.y < bar || v_uv.y > 1.0 - bar) srgb = vec3(0.0);
        } else if (u_dof_params.w < cur_aspect - 1e-4) {
            float bar = 0.5 * (1.0 - u_dof_params.w / cur_aspect);
            if (v_uv.x < bar || v_uv.x > 1.0 - bar) srgb = vec3(0.0);
        }
    }
    out_ldr = vec4(srgb, 1.0);
}
)GLSL";

constexpr const char* kParticleVertGlsl = R"GLSL(#version 460 core
layout(location = 0) in vec3 in_center;
layout(location = 1) in vec2 in_corner; // [-0.5..0.5]^2
layout(location = 2) in vec4 in_color;
layout(location = 3) in vec2 in_size_rot;

uniform mat4 u_view_proj;
uniform vec3 u_cam_right;
uniform vec3 u_cam_up;

out vec2 v_uv;
out vec4 v_color;

void main() {
    float cs = cos(in_size_rot.y);
    float sn = sin(in_size_rot.y);
    vec2 rot = vec2(in_corner.x * cs - in_corner.y * sn,
                    in_corner.x * sn + in_corner.y * cs) * in_size_rot.x;
    vec3 wp = in_center + u_cam_right * rot.x + u_cam_up * rot.y;
    gl_Position = u_view_proj * vec4(wp, 1.0);
    v_uv = in_corner + vec2(0.5);
    v_color = in_color;
}
)GLSL";

constexpr const char* kParticleFragGlsl = R"GLSL(#version 460 core
in vec2 v_uv;
in vec4 v_color;

uniform sampler2D u_part_tex;
uniform int u_use_tex;
out vec4 out_hdr;

void main() {
    vec2 d = v_uv * 2.0 - 1.0;
    float r2 = dot(d, d);
    if (u_use_tex == 0 && r2 > 1.0) discard;
    float radial = clamp(1.0 - r2, 0.0, 1.0);
    radial = radial * radial;
    vec4 col = v_color;
    if (u_use_tex != 0) {
        col *= texture(u_part_tex, v_uv);
    } else {
        col.a *= radial;
        col.rgb *= (0.75 + 1.25 * radial);
    }
    if (col.a <= 0.002) discard;
    out_hdr = col;
}
)GLSL";

constexpr const char* kUiVertGlsl = R"GLSL(#version 460 core
layout(location = 0) in vec2 in_pos;
layout(location = 1) in vec2 in_uv;
layout(location = 2) in uint in_color;
layout(location = 3) in uint in_flags;

uniform vec2 u_inv_viewport;

out vec2 v_uv;
out vec4 v_color;
flat out uint v_flags;

void main() {
    vec2 ndc = vec2((in_pos.x * u_inv_viewport.x) * 2.0 - 1.0,
                    1.0 - (in_pos.y * u_inv_viewport.y) * 2.0);
    gl_Position = vec4(ndc, 0.0, 1.0);
    v_uv = in_uv;
    v_color = unpackUnorm4x8(in_color);
    v_flags = in_flags;
}
)GLSL";

constexpr const char* kUiFragGlsl = R"GLSL(#version 460 core
in vec2 v_uv;
in vec4 v_color;
flat in uint v_flags;

uniform sampler2D u_ui_tex;
out vec4 out_color;

void main() {
    if (v_flags == 0u) {
        out_color = v_color;
    } else if (v_flags == 1u) {
        out_color = v_color * texture(u_ui_tex, v_uv);
    } else {
        float dist = texture(u_ui_tex, v_uv).r;
        float width = max(fwidth(dist), 0.02);
        float alpha = smoothstep(0.5 - width, 0.5 + width, dist);
        out_color = vec4(v_color.rgb, v_color.a * alpha);
    }
}
)GLSL";

struct GlTerrainVertex {
    float pos[3];
    float normal[3];
    float albedo[3];
    float rm[2];
};

struct GlParticleVertex {
    float center[3];
    float corner[2];
    float color[4];
    float size_rot[2];
};
static_assert(sizeof(GlParticleVertex) == 44u);

uint32_t query_context_glsl_version_num(const GlDispatchTable& g) noexcept {
    if (!g.get_string) return 460u;
    const auto* sl = g.get_string(gl::kGlShadingLanguageVersion);
    if (!sl) return 460u;
    const char* s = reinterpret_cast<const char*>(sl);
    uint32_t major = 0u;
    uint32_t minor = 0u;
    while (*s >= '0' && *s <= '9') {
        major = major * 10u + static_cast<uint32_t>(*s - '0');
        ++s;
    }
    if (*s == '.') {
        ++s;
        uint32_t digits = 0u;
        while (*s >= '0' && *s <= '9' && digits < 2u) {
            minor = minor * 10u + static_cast<uint32_t>(*s - '0');
            ++s;
            ++digits;
        }
        if (digits == 1u) minor *= 10u;
    }
    const uint32_t ver = major * 100u + minor;
    return (ver >= 330u && ver <= 460u) ? ver : 460u;
}

// Compute shaders and storage buffers are core since OpenGL 4.3. macOS stops at 4.1, and a context can fall back to 3.3.
bool context_has_compute(const GlDispatchTable& g) noexcept {
    return query_context_glsl_version_num(g) >= 430u;
}

bool is_software_gl_renderer(std::string_view device_name) noexcept {
    std::string lower;
    lower.reserve(device_name.size());
    for (char ch : device_name) {
        unsigned char uc = static_cast<unsigned char>(ch);
        if (uc >= 'A' && uc <= 'Z') uc = static_cast<unsigned char>(uc + ('a' - 'A'));
        lower.push_back(static_cast<char>(uc));
    }
    return lower.find("llvmpipe") != std::string::npos ||
           lower.find("softpipe") != std::string::npos ||
           lower.find("swrast") != std::string::npos ||
           lower.find("software") != std::string::npos;
}

Result<gl::GLuint> compile_gl_shader(const GlDispatchTable& g,
                                     gl::GLenum type,
                                     std::string_view src) {
    // Mesa llvmpipe (GL 4.5) and macOS CGL (GL 4.1) may report GLSL < 460;
    // Stratum shaders avoid 460-only syntax so adapting the #version directive is clean.
    std::string adapted;
    constexpr std::string_view kVer460 = "#version 460 core";
    if (src.starts_with(kVer460)) {
        const uint32_t ctx_glsl = query_context_glsl_version_num(g);
        if (ctx_glsl < 460u) {
            adapted = std::format("#version {} core", ctx_glsl);
            adapted.append(src.substr(kVer460.size()));
            src = adapted;
        }
    }

    const gl::GLuint sh = g.create_shader(type);
    if (sh == 0u) {
        return std::unexpected(make_error(ErrorCode::Internal, "glCreateShader returned 0"));
    }
    const char* data = src.data();
    const gl::GLint len = static_cast<gl::GLint>(src.size());
    g.shader_source(sh, 1, &data, &len);
    g.compile_shader(sh);

    gl::GLint ok = 0;
    g.get_shaderiv(sh, gl::kGlCompileStatus, &ok);
    if (ok == 0) {
        gl::GLint log_len = 0;
        g.get_shaderiv(sh, gl::kGlInfoLogLength, &log_len);
        std::string info(static_cast<size_t>(std::max<gl::GLint>(1, log_len)), '\0');
        gl::GLsizei written = 0;
        g.get_shader_info_log(sh, static_cast<gl::GLsizei>(info.size()), &written, info.data());
        info.resize(static_cast<size_t>(std::max<gl::GLsizei>(0, written)));
        g.delete_shader(sh);
        return std::unexpected(make_error(ErrorCode::ValidationError,
                                          "OpenGL shader compile failed: " + info));
    }
    return sh;
}

Result<gl::GLuint> link_gl_program(const GlDispatchTable& g,
                                   std::string_view vs_src,
                                   std::string_view fs_src) {
    auto vs = compile_gl_shader(g, gl::kGlVertexShader, vs_src);
    if (!vs) return std::unexpected(vs.error());
    auto fs = compile_gl_shader(g, gl::kGlFragmentShader, fs_src);
    if (!fs) {
        g.delete_shader(*vs);
        return std::unexpected(fs.error());
    }

    const gl::GLuint prog = g.create_program();
    g.attach_shader(prog, *vs);
    g.attach_shader(prog, *fs);
    g.link_program(prog);
    g.delete_shader(*vs);
    g.delete_shader(*fs);

    gl::GLint ok = 0;
    g.get_programiv(prog, gl::kGlLinkStatus, &ok);
    if (ok == 0) {
        gl::GLint log_len = 0;
        g.get_programiv(prog, gl::kGlInfoLogLength, &log_len);
        std::string info(static_cast<size_t>(std::max<gl::GLint>(1, log_len)), '\0');
        gl::GLsizei written = 0;
        g.get_program_info_log(prog, static_cast<gl::GLsizei>(info.size()), &written, info.data());
        info.resize(static_cast<size_t>(std::max<gl::GLsizei>(0, written)));
        g.delete_program(prog);
        return std::unexpected(make_error(ErrorCode::ValidationError,
                                          "OpenGL program link failed: " + info));
    }
    return prog;
}

void compute_gl_normal_mat3_col_major(const Mat4& wm, float out_col_major[9]) noexcept {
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

    out_col_major[0] = c00 * s; out_col_major[1] = c10 * s; out_col_major[2] = c20 * s;
    out_col_major[3] = c01 * s; out_col_major[4] = c11 * s; out_col_major[5] = c21 * s;
    out_col_major[6] = c02 * s; out_col_major[7] = c12 * s; out_col_major[8] = c22 * s;
}

// CPU 4-bone Linear Blend Skinning -> PackedVertex array for GPU upload
void skin_vertices_lbs(std::span<const RhiSkinnedVertex> src,
                       std::span<const Mat4> bones,
                       std::vector<assets::PackedVertex>& out) {
    out.resize(src.size());
    const size_t bone_count = bones.size();
    for (size_t i = 0u; i < src.size(); ++i) {
        const RhiSkinnedVertex& sv = src[i];
        Vec3 sp(0.0f);
        Vec3 sn(0.0f);
        Vec3 st(0.0f);
        float wsum = 0.0f;
        const Vec4 p4(sv.pos[0], sv.pos[1], sv.pos[2], 1.0f);
        const Vec4 n4(sv.normal[0], sv.normal[1], sv.normal[2], 0.0f);
        const Vec4 t4(sv.tangent[0], sv.tangent[1], sv.tangent[2], 0.0f);

        for (int b = 0; b < 4; ++b) {
            const float w = sv.weights[b];
            if (w <= 0.0f) continue;
            const uint16_t j = sv.joints[b];
            if (j < bone_count) {
                const Mat4& bm = bones[j];
                sp += (bm * p4).xyz() * w;
                sn += (bm * n4).xyz() * w;
                st += (bm * t4).xyz() * w;
                wsum += w;
            }
        }
        if (wsum <= 1e-4f) {
            sp = p4.xyz();
            sn = n4.xyz();
            st = t4.xyz();
        }
        const Vec3 nn = (length_sq(sn) > 1e-6f) ? normalize(sn) : Vec3(0.0f, 1.0f, 0.0f);
        const Vec3 nt = (length_sq(st) > 1e-6f) ? normalize(st) : Vec3(1.0f, 0.0f, 0.0f);
        out[i] = assets::pack_vertex(sp.to_float3(), nn.to_float3(), nt.to_float3(),
                                     Float2{sv.uv[0], sv.uv[1]});
    }
}

} // namespace

GlRhiBackend::~GlRhiBackend() {
    shutdown();
}

bool GlRhiBackend::make_context_current() noexcept {
    if (sdl_gl_ctx_ && config_.window) {
        return config_.window->make_gl_current(sdl_gl_ctx_);
    }
    if (headless_egl_.is_initialized()) {
        return headless_egl_.make_current();
    }
    if (headless_wgl_.is_initialized()) {
        return headless_wgl_.make_current();
    }
    if (headless_cgl_.is_initialized()) {
        return headless_cgl_.make_current();
    }
    return false;
}

Status GlRhiBackend::create_shaders() {
    auto s0 = link_gl_program(gl_, kShadowVertGlsl, kShadowFragGlsl);
    if (!s0) return std::unexpected(s0.error());
    shadow_prog_ = *s0;

    auto s1 = link_gl_program(gl_, kSkyVertGlsl, build_sky_frag_glsl());
    if (!s1) return std::unexpected(s1.error());
    sky_prog_ = *s1;

    auto s2 = link_gl_program(gl_, build_pbr_vert_glsl(), build_pbr_frag_glsl());
    if (!s2) return std::unexpected(s2.error());
    pbr_prog_ = *s2;

    auto s3 = link_gl_program(gl_, build_terrain_vert_glsl(), build_terrain_frag_glsl());
    if (!s3) return std::unexpected(s3.error());
    terrain_prog_ = *s3;

    auto s4 = link_gl_program(gl_, kTonemapVertGlsl, kBloomDownFragGlsl);
    if (!s4) return std::unexpected(s4.error());
    bloom_down_prog_ = *s4;

    auto s5 = link_gl_program(gl_, kTonemapVertGlsl, kBloomUpFragGlsl);
    if (!s5) return std::unexpected(s5.error());
    bloom_up_prog_ = *s5;

    auto s6 = link_gl_program(gl_, kTonemapVertGlsl, kTonemapFragGlsl);
    if (!s6) return std::unexpected(s6.error());
    tonemap_prog_ = *s6;

    auto s7 = link_gl_program(gl_, kParticleVertGlsl, kParticleFragGlsl);
    if (!s7) return std::unexpected(s7.error());
    particle_prog_ = *s7;

    auto s8 = link_gl_program(gl_, kUiVertGlsl, kUiFragGlsl);
    if (!s8) return std::unexpected(s8.error());
    ui_prog_ = *s8;

    // Bind SceneBlock std140 UBO -> binding 0 ONCE across all programs that use it
    auto bind_scene_block = [&](gl::GLuint prog) {
        if (!gl_.get_uniform_block_index || !gl_.uniform_block_binding) return;
        const gl::GLuint idx = gl_.get_uniform_block_index(prog, "SceneBlock");
        if (idx != 0xFFFFFFFFu) {
            gl_.uniform_block_binding(prog, idx, 0u);
        }
    };
    bind_scene_block(sky_prog_);
    bind_scene_block(pbr_prog_);
    bind_scene_block(terrain_prog_);

    // Set fixed texture unit bindings ONCE per program
    gl_.use_program(pbr_prog_);
    gl_.uniform_1i(gl_.get_uniform_location(pbr_prog_, "u_albedo_tex"), 0);
    gl_.uniform_1i(gl_.get_uniform_location(pbr_prog_, "u_csm_shadow_map"), 1);
    gl_.uniform_1i(gl_.get_uniform_location(pbr_prog_, "u_normal_tex"), 2);
    gl_.uniform_1i(gl_.get_uniform_location(pbr_prog_, "u_orm_tex"), 3);
    gl_.uniform_1i(gl_.get_uniform_location(pbr_prog_, "u_emissive_tex"), 4);

    gl_.use_program(terrain_prog_);
    gl_.uniform_1i(gl_.get_uniform_location(terrain_prog_, "u_csm_shadow_map"), 1);

    gl_.use_program(bloom_down_prog_);
    gl_.uniform_1i(gl_.get_uniform_location(bloom_down_prog_, "u_src_tex"), 0);

    gl_.use_program(bloom_up_prog_);
    gl_.uniform_1i(gl_.get_uniform_location(bloom_up_prog_, "u_src_tex"), 0);

    gl_.use_program(tonemap_prog_);
    gl_.uniform_1i(gl_.get_uniform_location(tonemap_prog_, "u_hdr_tex"), 0);
    gl_.uniform_1i(gl_.get_uniform_location(tonemap_prog_, "u_depth_tex"), 1);
    gl_.uniform_1i(gl_.get_uniform_location(tonemap_prog_, "u_bloom_tex"), 2);

    gl_.use_program(particle_prog_);
    gl_.uniform_1i(gl_.get_uniform_location(particle_prog_, "u_part_tex"), 0);

    gl_.use_program(ui_prog_);
    gl_.uniform_1i(gl_.get_uniform_location(ui_prog_, "u_ui_tex"), 0);
    gl_.use_program(0u);

    // Cache ALL per-draw / per-pass uniform locations ONCE (zero per-frame glGetUniformLocation!)
    locs_ = CachedGlLocs{};
    locs_.shadow_light_mvp = gl_.get_uniform_location(shadow_prog_, "u_light_mvp");
    locs_.pbr_model = gl_.get_uniform_location(pbr_prog_, "u_model");
    locs_.pbr_normal_mat = gl_.get_uniform_location(pbr_prog_, "u_normal_mat");
    locs_.pbr_base_color = gl_.get_uniform_location(pbr_prog_, "u_base_color");
    locs_.pbr_params = gl_.get_uniform_location(pbr_prog_, "u_pbr_params");
    locs_.pbr_emissive_color = gl_.get_uniform_location(pbr_prog_, "u_emissive_color");
    locs_.pbr_tex_flags = gl_.get_uniform_location(pbr_prog_, "u_tex_flags");
    locs_.pbr_alpha_mode = gl_.get_uniform_location(pbr_prog_, "u_alpha_mode");
    locs_.terrain_offset = gl_.get_uniform_location(terrain_prog_, "u_offset");
    locs_.bloom_down_texel = gl_.get_uniform_location(bloom_down_prog_, "u_texel_size");
    locs_.bloom_down_threshold = gl_.get_uniform_location(bloom_down_prog_, "u_threshold");
    locs_.bloom_up_texel = gl_.get_uniform_location(bloom_up_prog_, "u_texel_size");
    locs_.tonemap_exposure = gl_.get_uniform_location(tonemap_prog_, "u_exposure");
    locs_.tonemap_bloom_int = gl_.get_uniform_location(tonemap_prog_, "u_bloom_intensity");
    locs_.tonemap_debug_mode = gl_.get_uniform_location(tonemap_prog_, "u_debug_view_mode");
    locs_.tonemap_dof_params = gl_.get_uniform_location(tonemap_prog_, "u_dof_params");
    locs_.tonemap_fade_rgba = gl_.get_uniform_location(tonemap_prog_, "u_fade_rgba");
    locs_.tonemap_cine_misc = gl_.get_uniform_location(tonemap_prog_, "u_cine_misc");
    locs_.particle_vp = gl_.get_uniform_location(particle_prog_, "u_view_proj");
    locs_.particle_cam_right = gl_.get_uniform_location(particle_prog_, "u_cam_right");
    locs_.particle_cam_up = gl_.get_uniform_location(particle_prog_, "u_cam_up");
    locs_.particle_use_tex = gl_.get_uniform_location(particle_prog_, "u_use_tex");
    locs_.ui_inv_viewport = gl_.get_uniform_location(ui_prog_, "u_inv_viewport");

    return {};
}

void GlRhiBackend::destroy_shaders() noexcept {
    auto del = [&](gl::GLuint& p) {
        if (p != 0u && gl_.delete_program) {
            gl_.delete_program(p);
            p = 0u;
        }
    };
    del(shadow_prog_);
    del(sky_prog_);
    del(pbr_prog_);
    del(terrain_prog_);
    del(bloom_down_prog_);
    del(bloom_up_prog_);
    del(tonemap_prog_);
    del(particle_prog_);
    del(ui_prog_);
    locs_ = CachedGlLocs{};
}

Status GlRhiBackend::create_framebuffers(uint32_t width, uint32_t height, uint32_t shadow_size) {
    destroy_framebuffers();
    shadow_size_ = shadow_size;

    // 1. 3-Cascade CSM Shadow Depth Array FBO (GL_TEXTURE_2D_ARRAY)
    gl_.gen_textures(1, &shadow_tex_);
    gl_.bind_texture(gl::kGlTexture2DArray, shadow_tex_);
    gl_.tex_image_3d(gl::kGlTexture2DArray, 0, static_cast<gl::GLint>(gl::kGlDepthComponent32f),
                     static_cast<gl::GLsizei>(shadow_size_), static_cast<gl::GLsizei>(shadow_size_),
                     static_cast<gl::GLsizei>(kCsmCascades),
                     0, gl::kGlDepthComponent, gl::kGlFloat, nullptr);
    gl_.tex_parameteri(gl::kGlTexture2DArray, gl::kGlTextureMinFilter, static_cast<gl::GLint>(gl::kGlNearest));
    gl_.tex_parameteri(gl::kGlTexture2DArray, gl::kGlTextureMagFilter, static_cast<gl::GLint>(gl::kGlNearest));
    gl_.tex_parameteri(gl::kGlTexture2DArray, gl::kGlTextureWrapS, static_cast<gl::GLint>(gl::kGlClampToBorder));
    gl_.tex_parameteri(gl::kGlTexture2DArray, gl::kGlTextureWrapT, static_cast<gl::GLint>(gl::kGlClampToBorder));
    const float border_white[4] = {1.0f, 1.0f, 1.0f, 1.0f};
    gl_.tex_parameterfv(gl::kGlTexture2DArray, gl::kGlTextureBorderColor, border_white);

    gl_.gen_framebuffers(1, &shadow_fbo_);
    gl_.bind_framebuffer(gl::kGlFramebuffer, shadow_fbo_);
    gl_.framebuffer_texture_layer(gl::kGlFramebuffer, gl::kGlDepthAttachment, shadow_tex_, 0, 0);
    gl_.draw_buffer(gl::kGlNone);
    gl_.read_buffer(gl::kGlNone);
    if (gl_.check_framebuffer_status(gl::kGlFramebuffer) != gl::kGlFramebufferComplete) {
        return std::unexpected(make_error(ErrorCode::Internal, "OpenGL CSM shadow FBO incomplete"));
    }

    // 2. HDR Color (RGBA16F) + Depth (D32F) FBO
    gl_.gen_textures(1, &hdr_color_tex_);
    gl_.bind_texture(gl::kGlTexture2D, hdr_color_tex_);
    gl_.tex_image_2d(gl::kGlTexture2D, 0, static_cast<gl::GLint>(gl::kGlRgba16f),
                     static_cast<gl::GLsizei>(width), static_cast<gl::GLsizei>(height),
                     0, gl::kGlRgba, gl::kGlFloat, nullptr);
    gl_.tex_parameteri(gl::kGlTexture2D, gl::kGlTextureMinFilter, static_cast<gl::GLint>(gl::kGlLinear));
    gl_.tex_parameteri(gl::kGlTexture2D, gl::kGlTextureMagFilter, static_cast<gl::GLint>(gl::kGlLinear));
    gl_.tex_parameteri(gl::kGlTexture2D, gl::kGlTextureWrapS, static_cast<gl::GLint>(gl::kGlClampToEdge));
    gl_.tex_parameteri(gl::kGlTexture2D, gl::kGlTextureWrapT, static_cast<gl::GLint>(gl::kGlClampToEdge));

    gl_.gen_textures(1, &hdr_depth_tex_);
    gl_.bind_texture(gl::kGlTexture2D, hdr_depth_tex_);
    gl_.tex_image_2d(gl::kGlTexture2D, 0, static_cast<gl::GLint>(gl::kGlDepthComponent32f),
                     static_cast<gl::GLsizei>(width), static_cast<gl::GLsizei>(height),
                     0, gl::kGlDepthComponent, gl::kGlFloat, nullptr);
    gl_.tex_parameteri(gl::kGlTexture2D, gl::kGlTextureMinFilter, static_cast<gl::GLint>(gl::kGlNearest));
    gl_.tex_parameteri(gl::kGlTexture2D, gl::kGlTextureMagFilter, static_cast<gl::GLint>(gl::kGlNearest));

    gl_.gen_framebuffers(1, &hdr_fbo_);
    gl_.bind_framebuffer(gl::kGlFramebuffer, hdr_fbo_);
    gl_.framebuffer_texture_2d(gl::kGlFramebuffer, gl::kGlColorAttachment0, gl::kGlTexture2D, hdr_color_tex_, 0);
    gl_.framebuffer_texture_2d(gl::kGlFramebuffer, gl::kGlDepthAttachment, gl::kGlTexture2D, hdr_depth_tex_, 0);
    if (gl_.check_framebuffer_status(gl::kGlFramebuffer) != gl::kGlFramebufferComplete) {
        return std::unexpected(make_error(ErrorCode::Internal, "OpenGL HDR FBO incomplete"));
    }

    // 3. 3-Mip Half-Res Bloom Chain (RGBA16F)
    uint32_t bw = std::max(1u, width / 2u);
    uint32_t bh = std::max(1u, height / 2u);
    for (uint32_t m = 0u; m < kBloomMips; ++m) {
        bloom_w_[m] = bw;
        bloom_h_[m] = bh;
        gl_.gen_textures(1, &bloom_tex_[m]);
        gl_.bind_texture(gl::kGlTexture2D, bloom_tex_[m]);
        gl_.tex_image_2d(gl::kGlTexture2D, 0, static_cast<gl::GLint>(gl::kGlRgba16f),
                         static_cast<gl::GLsizei>(bw), static_cast<gl::GLsizei>(bh),
                         0, gl::kGlRgba, gl::kGlFloat, nullptr);
        gl_.tex_parameteri(gl::kGlTexture2D, gl::kGlTextureMinFilter, static_cast<gl::GLint>(gl::kGlLinear));
        gl_.tex_parameteri(gl::kGlTexture2D, gl::kGlTextureMagFilter, static_cast<gl::GLint>(gl::kGlLinear));
        gl_.tex_parameteri(gl::kGlTexture2D, gl::kGlTextureWrapS, static_cast<gl::GLint>(gl::kGlClampToEdge));
        gl_.tex_parameteri(gl::kGlTexture2D, gl::kGlTextureWrapT, static_cast<gl::GLint>(gl::kGlClampToEdge));

        gl_.gen_framebuffers(1, &bloom_fbo_[m]);
        gl_.bind_framebuffer(gl::kGlFramebuffer, bloom_fbo_[m]);
        gl_.framebuffer_texture_2d(gl::kGlFramebuffer, gl::kGlColorAttachment0, gl::kGlTexture2D, bloom_tex_[m], 0);
        if (gl_.check_framebuffer_status(gl::kGlFramebuffer) != gl::kGlFramebufferComplete) {
            return std::unexpected(make_error(ErrorCode::Internal, "OpenGL Bloom FBO incomplete"));
        }
        bw = std::max(1u, bw / 2u);
        bh = std::max(1u, bh / 2u);
    }

    // 4. LDR Color (RGBA8) FBO for ACES tonemapped output & glReadPixels
    gl_.gen_textures(1, &ldr_color_tex_);
    gl_.bind_texture(gl::kGlTexture2D, ldr_color_tex_);
    gl_.tex_image_2d(gl::kGlTexture2D, 0, static_cast<gl::GLint>(gl::kGlRgba8),
                     static_cast<gl::GLsizei>(width), static_cast<gl::GLsizei>(height),
                     0, gl::kGlRgba, gl::kGlUnsignedByte, nullptr);
    gl_.tex_parameteri(gl::kGlTexture2D, gl::kGlTextureMinFilter, static_cast<gl::GLint>(gl::kGlLinear));
    gl_.tex_parameteri(gl::kGlTexture2D, gl::kGlTextureMagFilter, static_cast<gl::GLint>(gl::kGlLinear));

    gl_.gen_framebuffers(1, &ldr_fbo_);
    gl_.bind_framebuffer(gl::kGlFramebuffer, ldr_fbo_);
    gl_.framebuffer_texture_2d(gl::kGlFramebuffer, gl::kGlColorAttachment0, gl::kGlTexture2D, ldr_color_tex_, 0);
    if (gl_.check_framebuffer_status(gl::kGlFramebuffer) != gl::kGlFramebufferComplete) {
        return std::unexpected(make_error(ErrorCode::Internal, "OpenGL LDR FBO incomplete"));
    }

    gl_.bind_framebuffer(gl::kGlFramebuffer, 0u);

    // Tracked readback scratch buffer under MemoryTag::Render
    readback_scratch_bytes_ = static_cast<size_t>(width) * static_cast<size_t>(height) * 4u;
    readback_scratch_ = static_cast<uint8_t*>(tracked_alloc(readback_scratch_bytes_, 16u, MemoryTag::Render));
    if (!readback_scratch_) {
        readback_scratch_bytes_ = 0u;
        return std::unexpected(make_error(ErrorCode::OutOfMemory, "Failed to allocate GL readback buffer"));
    }
    tracked_cpu_bytes_ = static_cast<uint64_t>(readback_scratch_bytes_);
    return {};
}

void GlRhiBackend::destroy_framebuffers() noexcept {
    if (readback_scratch_) {
        tracked_free(readback_scratch_, readback_scratch_bytes_, MemoryTag::Render);
        readback_scratch_ = nullptr;
        readback_scratch_bytes_ = 0u;
    }
    tracked_cpu_bytes_ = 0u;

    auto del_fbo = [&](gl::GLuint& f) {
        if (f != 0u && gl_.delete_framebuffers) {
            gl_.delete_framebuffers(1, &f);
            f = 0u;
        }
    };
    auto del_tex = [&](gl::GLuint& t) {
        if (t != 0u && gl_.delete_textures) {
            gl_.delete_textures(1, &t);
            t = 0u;
        }
    };
    del_fbo(shadow_fbo_);
    del_fbo(hdr_fbo_);
    del_fbo(ldr_fbo_);
    del_tex(shadow_tex_);
    del_tex(hdr_color_tex_);
    del_tex(hdr_depth_tex_);
    del_tex(ldr_color_tex_);
    for (uint32_t m = 0u; m < kBloomMips; ++m) {
        del_fbo(bloom_fbo_[m]);
        del_tex(bloom_tex_[m]);
        bloom_w_[m] = 0u;
        bloom_h_[m] = 0u;
    }
}

Status GlRhiBackend::create_default_textures() {
    auto make_1x1 = [&](gl::GLuint& out_tex, uint8_t r, uint8_t g, uint8_t b, uint8_t a) {
        gl_.gen_textures(1, &out_tex);
        gl_.bind_texture(gl::kGlTexture2D, out_tex);
        const uint8_t px[4] = {r, g, b, a};
        gl_.tex_image_2d(gl::kGlTexture2D, 0, static_cast<gl::GLint>(gl::kGlRgba8),
                         1, 1, 0, gl::kGlRgba, gl::kGlUnsignedByte, px);
        gl_.tex_parameteri(gl::kGlTexture2D, gl::kGlTextureMinFilter, static_cast<gl::GLint>(gl::kGlNearest));
        gl_.tex_parameteri(gl::kGlTexture2D, gl::kGlTextureMagFilter, static_cast<gl::GLint>(gl::kGlNearest));
    };
    make_1x1(default_white_tex_, 255u, 255u, 255u, 255u);
    make_1x1(default_normal_tex_, 128u, 128u, 255u, 255u);
    make_1x1(default_orm_tex_, 255u, 255u, 0u, 255u);
    make_1x1(default_black_tex_, 0u, 0u, 0u, 255u);
    return {};
}

void GlRhiBackend::destroy_cached_resources() noexcept {
    for (auto& [id, m] : meshes_) {
        (void)id;
        if (m.vao && gl_.delete_vertex_arrays) gl_.delete_vertex_arrays(1, &m.vao);
        if (m.vbo && gl_.delete_buffers) gl_.delete_buffers(1, &m.vbo);
        if (m.ebo && gl_.delete_buffers) gl_.delete_buffers(1, &m.ebo);
    }
    meshes_.clear();

    for (auto& [id, tm] : terrains_) {
        (void)id;
        if (tm.vao && gl_.delete_vertex_arrays) gl_.delete_vertex_arrays(1, &tm.vao);
        if (tm.vbo && gl_.delete_buffers) gl_.delete_buffers(1, &tm.vbo);
        if (tm.ebo && gl_.delete_buffers) gl_.delete_buffers(1, &tm.ebo);
    }
    terrains_.clear();

    for (auto& [id, tex] : textures_) {
        (void)id;
        if (tex && gl_.delete_textures) gl_.delete_textures(1, &tex);
    }
    textures_.clear();

    for (auto& [id, tex] : linear_textures_) {
        (void)id;
        if (tex && gl_.delete_textures) gl_.delete_textures(1, &tex);
    }
    linear_textures_.clear();

    auto del_tex = [&](gl::GLuint& t) {
        if (t && gl_.delete_textures) {
            gl_.delete_textures(1, &t);
            t = 0u;
        }
    };
    auto del_buf = [&](gl::GLuint& b) {
        if (b && gl_.delete_buffers) {
            gl_.delete_buffers(1, &b);
            b = 0u;
        }
    };
    auto del_vao = [&](gl::GLuint& v) {
        if (v && gl_.delete_vertex_arrays) {
            gl_.delete_vertex_arrays(1, &v);
            v = 0u;
        }
    };

    del_tex(default_white_tex_);
    del_tex(default_normal_tex_);
    del_tex(default_orm_tex_);
    del_tex(default_black_tex_);
    del_tex(ui_font_tex_);
    ui_font_w_ = 0u;
    ui_font_h_ = 0u;
    ui_font_hash_ = 0ULL;

    del_buf(scene_ubo_);
    del_vao(skinned_vao_);
    del_buf(skinned_vbo_);
    del_buf(skinned_ebo_);
    del_vao(particle_vao_);
    del_buf(particle_vbo_);
    del_vao(ui_vao_);
    del_buf(ui_vbo_);
    del_buf(ui_ebo_);
    del_vao(empty_vao_);
    if (frame_timer_query_ != 0u && gl_.delete_queries) {
        gl_.delete_queries(1, &frame_timer_query_);
        frame_timer_query_ = 0u;
    }
}

Status GlRhiBackend::init(const RhiDeviceConfig& config) {
    shutdown();
    if (config.width == 0u || config.height == 0u) {
        return std::unexpected(make_error(ErrorCode::InvalidArgument, "GlRhiBackend dimensions must be non-zero"));
    }
    config_ = config;

    std::string ctx_suffix;
    if (!config_.headless && config_.window != nullptr && config_.window->is_opengl()) {
        sdl_gl_ctx_ = config_.window->create_gl_context();
        if (!sdl_gl_ctx_ || !config_.window->make_gl_current(sdl_gl_ctx_)) {
            shutdown();
            return std::unexpected(make_error(ErrorCode::Internal,
                                              "Failed to create windowed SDL3 OpenGL 4.6 Core context"));
        }
        if (auto st = gl_.load(nullptr, &platform::PlatformWindow::get_gl_proc_address); !st) {
            shutdown();
            return st;
        }
        ctx_suffix = "SDL3 Windowed GL";
    } else {
#if defined(_WIN32)
        if (auto st = headless_wgl_.init(); !st) {
            shutdown();
            return st;
        }
        if (auto st = gl_.load(nullptr, &HeadlessWglContext::get_proc_address); !st) {
            shutdown();
            return st;
        }
        ctx_suffix = std::string(headless_wgl_.context_info());
#elif defined(__APPLE__)
        if (auto st = headless_cgl_.init(); !st) {
            shutdown();
            return st;
        }
        if (auto st = gl_.load(nullptr, nullptr); !st) {
            shutdown();
            return st;
        }
        ctx_suffix = std::string(headless_cgl_.context_info());
#else
        if (auto st = egl_.load(); !st) {
            shutdown();
            return st;
        }
        if (auto st = headless_egl_.init(egl_); !st) {
            shutdown();
            return st;
        }
        if (auto st = gl_.load(egl_.get_proc_address, nullptr); !st) {
            shutdown();
            return st;
        }
        if (!headless_egl_.egl_version_string().empty()) {
            ctx_suffix = "EGL " + std::string(headless_egl_.egl_version_string());
        }
#endif
    }

    gl_.gen_vertex_arrays(1, &empty_vao_);
    gl_.gen_buffers(1, &scene_ubo_);
    gl_.bind_buffer(gl::kGlUniformBuffer, scene_ubo_);
    gl_.buffer_data(gl::kGlUniformBuffer, static_cast<gl::GLsizeiptr>(sizeof(GlSceneUbo)), nullptr, gl::kGlDynamicDraw);
    gl_.bind_buffer_base(gl::kGlUniformBuffer, 0u, scene_ubo_);
    gl_.bind_buffer(gl::kGlUniformBuffer, 0u);

    if (auto st = create_default_textures(); !st) {
        shutdown();
        return st;
    }
    if (auto st = create_shaders(); !st) {
        shutdown();
        return st;
    }
    const uint32_t sres = std::clamp(config_.shadow_map_size, 512u, 2048u);
    if (auto st = create_framebuffers(config_.width, config_.height, sres); !st) {
        shutdown();
        return st;
    }

    caps_.backend = RhiBackendKind::OpenGL;
    if (const auto* r = gl_.get_string(gl::kGlRenderer)) {
        caps_.device_name = reinterpret_cast<const char*>(r);
    } else {
        caps_.device_name = "OpenGL 4.6 Core Device";
    }
    if (const auto* v = gl_.get_string(gl::kGlVersion)) {
        caps_.api_version = reinterpret_cast<const char*>(v);
    } else {
        caps_.api_version = "OpenGL 4.6 Core";
    }
    if (const auto* sl = gl_.get_string(gl::kGlShadingLanguageVersion)) {
        caps_.driver_info = std::string("GLSL ") + reinterpret_cast<const char*>(sl);
        if (!ctx_suffix.empty()) {
            caps_.driver_info += " | " + ctx_suffix;
        }
    }
    gl::GLint max_tex = 4096;
    gl_.get_integerv(gl::kGlMaxTextureSize, &max_tex);
    caps_.max_texture_dim = static_cast<uint32_t>(std::max<gl::GLint>(1024, max_tex));
    caps_.hardware_accelerated = !is_software_gl_renderer(caps_.device_name);
    caps_.supports_compute = context_has_compute(gl_);
    caps_.supports_headless = true;
    caps_.supports_shadows = true;
    caps_.supports_textures = true;

    core::log_info("RHI-GL", "Initialized OpenGL backend: '{}' ({} / {})",
                   caps_.device_name, caps_.api_version, caps_.driver_info);

    initialized_ = true;
    return {};
}

void GlRhiBackend::shutdown() noexcept {
    if (make_context_current()) {
        if (gl_.finish) gl_.finish();
        destroy_cached_resources();
        destroy_framebuffers();
        destroy_shaders();
    } else {
        if (readback_scratch_) {
            tracked_free(readback_scratch_, readback_scratch_bytes_, MemoryTag::Render);
            readback_scratch_ = nullptr;
            readback_scratch_bytes_ = 0u;
        }
        tracked_cpu_bytes_ = 0u;
        meshes_.clear();
        terrains_.clear();
        textures_.clear();
        linear_textures_.clear();
        frame_timer_query_ = 0u; // died with its context
    }

    if (sdl_gl_ctx_ && config_.window) {
        config_.window->destroy_gl_context(sdl_gl_ctx_);
        sdl_gl_ctx_ = nullptr;
    }
    headless_egl_.shutdown();
    headless_wgl_.shutdown();
    headless_cgl_.shutdown();
    gl_ = GlDispatchTable{};
    initialized_ = false;
}

Status GlRhiBackend::resize(uint32_t width, uint32_t height) {
    if (!initialized_) {
        return std::unexpected(make_error(ErrorCode::InvalidArgument, "GlRhiBackend not initialized"));
    }
    if (width == 0u || height == 0u) {
        return std::unexpected(make_error(ErrorCode::InvalidArgument, "Invalid GL resize dimensions"));
    }
    if (width == config_.width && height == config_.height) {
        return {};
    }
    if (!make_context_current()) {
        return std::unexpected(make_error(ErrorCode::Internal, "Failed to make GL context current for resize"));
    }
    config_.width = width;
    config_.height = height;
    return create_framebuffers(width, height, shadow_size_);
}

void GlRhiBackend::invalidate_mesh(uint64_t mesh_asset_id) noexcept {
    auto it = meshes_.find(mesh_asset_id);
    if (it == meshes_.end()) return;
    if (make_context_current()) {
        if (it->second.vao) gl_.delete_vertex_arrays(1, &it->second.vao);
        if (it->second.vbo) gl_.delete_buffers(1, &it->second.vbo);
        if (it->second.ebo) gl_.delete_buffers(1, &it->second.ebo);
    }
    meshes_.erase(it);
}

void GlRhiBackend::invalidate_texture(uint64_t tex_asset_id) noexcept {
    const bool ctx_ok = make_context_current();
    if (auto it = textures_.find(tex_asset_id); it != textures_.end()) {
        if (ctx_ok && it->second != 0u) gl_.delete_textures(1, &it->second);
        textures_.erase(it);
    }
    if (auto it = linear_textures_.find(tex_asset_id); it != linear_textures_.end()) {
        if (ctx_ok && it->second != 0u) gl_.delete_textures(1, &it->second);
        linear_textures_.erase(it);
    }
}

uint32_t GlRhiBackend::evict_unused_meshes(const assets::AssetRegistry& assets) noexcept {
    if (!initialized_ || meshes_.empty()) return 0u;
    std::vector<uint64_t> dead;
    for (const auto& [id, _] : meshes_) {
        if (assets.get_mesh(id) == nullptr) {
            dead.push_back(id);
        }
    }
    if (dead.empty()) return 0u;
    const bool ctx_ok = make_context_current();
    for (uint64_t id : dead) {
        auto it = meshes_.find(id);
        if (it == meshes_.end()) continue;
        if (ctx_ok) {
            if (it->second.vao) gl_.delete_vertex_arrays(1, &it->second.vao);
            if (it->second.vbo) gl_.delete_buffers(1, &it->second.vbo);
            if (it->second.ebo) gl_.delete_buffers(1, &it->second.ebo);
        }
        meshes_.erase(it);
    }
    return static_cast<uint32_t>(dead.size());
}

uint32_t GlRhiBackend::evict_unused_textures(const assets::AssetRegistry& assets) noexcept {
    if (!initialized_ || (textures_.empty() && linear_textures_.empty())) return 0u;
    std::vector<uint64_t> dead;
    for (const auto& [id, _] : textures_) {
        if (assets.get_texture(id) == nullptr) dead.push_back(id);
    }
    for (const auto& [id, _] : linear_textures_) {
        if (assets.get_texture(id) == nullptr) dead.push_back(id);
    }
    if (dead.empty()) return 0u;
    std::sort(dead.begin(), dead.end());
    dead.erase(std::unique(dead.begin(), dead.end()), dead.end());

    const bool ctx_ok = make_context_current();
    for (uint64_t id : dead) {
        if (auto it = textures_.find(id); it != textures_.end()) {
            if (ctx_ok && it->second != 0u) gl_.delete_textures(1, &it->second);
            textures_.erase(it);
        }
        if (auto it = linear_textures_.find(id); it != linear_textures_.end()) {
            if (ctx_ok && it->second != 0u) gl_.delete_textures(1, &it->second);
            linear_textures_.erase(it);
        }
    }
    return static_cast<uint32_t>(dead.size());
}

const GlRhiBackend::GlMesh* GlRhiBackend::ensure_mesh(
    uint64_t mesh_id,
    const assets::AssetRegistry& assets) {
    if (auto it = meshes_.find(mesh_id); it != meshes_.end()) {
        return &it->second;
    }
    const assets::MeshData* md = assets.get_mesh(mesh_id);
    if (!md || md->vertices.empty() || md->indices.empty()) {
        return nullptr;
    }

    GlMesh gm{};
    gm.index_count = static_cast<uint32_t>(md->indices.size());
    gm.bounding_sphere = md->bounding_sphere;

    gl_.gen_vertex_arrays(1, &gm.vao);
    gl_.gen_buffers(1, &gm.vbo);
    gl_.gen_buffers(1, &gm.ebo);

    gl_.bind_vertex_array(gm.vao);
    gl_.bind_buffer(gl::kGlArrayBuffer, gm.vbo);
    gl_.buffer_data(gl::kGlArrayBuffer,
                    static_cast<gl::GLsizeiptr>(md->vertices.size() * sizeof(assets::PackedVertex)),
                    md->vertices.data(), gl::kGlStaticDraw);

    gl_.bind_buffer(gl::kGlElementArrayBuffer, gm.ebo);
    gl_.buffer_data(gl::kGlElementArrayBuffer,
                    static_cast<gl::GLsizeiptr>(md->indices.size() * sizeof(uint32_t)),
                    md->indices.data(), gl::kGlStaticDraw);

    const gl::GLsizei stride = static_cast<gl::GLsizei>(sizeof(assets::PackedVertex));
    gl_.enable_vertex_attrib_array(0u);
    gl_.vertex_attrib_pointer(0u, 3, gl::kGlFloat, gl::kGlFalse, stride, reinterpret_cast<const void*>(0));
    gl_.enable_vertex_attrib_array(1u);
    gl_.vertex_attrib_i_pointer(1u, 1, gl::kGlUnsignedInt, stride, reinterpret_cast<const void*>(12));
    gl_.enable_vertex_attrib_array(2u);
    gl_.vertex_attrib_i_pointer(2u, 1, gl::kGlUnsignedInt, stride, reinterpret_cast<const void*>(16));
    gl_.enable_vertex_attrib_array(3u);
    gl_.vertex_attrib_i_pointer(3u, 1, gl::kGlUnsignedInt, stride, reinterpret_cast<const void*>(20));

    gl_.bind_vertex_array(0u);
    auto [ins, ok] = meshes_.emplace(mesh_id, gm);
    (void)ok;
    return &ins->second;
}

gl::GLuint GlRhiBackend::ensure_texture(uint64_t tex_id,
                                        const assets::AssetRegistry& assets,
                                        bool force_linear) {
    if (tex_id == 0u) return default_white_tex_;
    auto& cache = force_linear ? linear_textures_ : textures_;
    if (auto it = cache.find(tex_id); it != cache.end()) {
        return it->second;
    }
    const assets::TextureData* td = assets.get_texture(tex_id);
    if (!td || td->width == 0u || td->height == 0u || !td->has_pixel_payload()) {
        return default_white_tex_;
    }

    const uint8_t* pixels = nullptr;
    std::vector<uint8_t> decoded_tmp;
    if (!td->rgba8.empty()) {
        pixels = td->rgba8.data();
    } else if (td->is_block_compressed()) {
        auto dec = assets::decompress_texture_to_rgba8(*td, false);
        if (!dec || dec->rgba8.empty()) {
            return default_white_tex_;
        }
        decoded_tmp = std::move(dec->rgba8);
        pixels = decoded_tmp.data();
    } else {
        return default_white_tex_;
    }

    gl::GLuint tex = 0u;
    gl_.gen_textures(1, &tex);
    gl_.bind_texture(gl::kGlTexture2D, tex);
    gl_.pixel_storei(gl::kGlUnpackAlignment, 1);
    const bool use_srgb = (!force_linear && td->srgb);
    const gl::GLint internal_fmt = use_srgb
        ? static_cast<gl::GLint>(gl::kGlSrgb8Alpha8)
        : static_cast<gl::GLint>(gl::kGlRgba8);
    gl_.tex_image_2d(gl::kGlTexture2D, 0, internal_fmt,
                     static_cast<gl::GLsizei>(td->width), static_cast<gl::GLsizei>(td->height),
                     0, gl::kGlRgba, gl::kGlUnsignedByte, pixels);
    gl_.generate_mipmap(gl::kGlTexture2D);
    gl_.tex_parameteri(gl::kGlTexture2D, gl::kGlTextureMinFilter, static_cast<gl::GLint>(gl::kGlLinearMipmapLinear));
    gl_.tex_parameteri(gl::kGlTexture2D, gl::kGlTextureMagFilter, static_cast<gl::GLint>(gl::kGlLinear));
    gl_.tex_parameteri(gl::kGlTexture2D, gl::kGlTextureWrapS, static_cast<gl::GLint>(gl::kGlRepeat));
    gl_.tex_parameteri(gl::kGlTexture2D, gl::kGlTextureWrapT, static_cast<gl::GLint>(gl::kGlRepeat));

    cache.emplace(tex_id, tex);
    return tex;
}

Status GlRhiBackend::verify_compile_glsl(ShaderStage stage, std::string_view glsl_source) {
    if (!initialized_ || !make_context_current()) {
        return std::unexpected(make_error(ErrorCode::InvalidArgument, "GlRhiBackend not initialized"));
    }
    gl::GLenum gl_type = gl::kGlFragmentShader;
    switch (stage) {
        case ShaderStage::Vertex:   gl_type = gl::kGlVertexShader; break;
        case ShaderStage::Fragment: gl_type = gl::kGlFragmentShader; break;
        case ShaderStage::Compute:  gl_type = gl::kGlComputeShader; break;
        default:
            return std::unexpected(make_error(ErrorCode::Unsupported, "Unsupported GLSL stage for GL compile check"));
    }
    auto sh = compile_gl_shader(gl_, gl_type, glsl_source);
    if (!sh) return std::unexpected(sh.error());
    gl_.delete_shader(*sh);
    return {};
}

Status GlRhiBackend::verify_compile_spirv(std::span<const uint32_t> spv_words,
                                          ShaderCache* cache,
                                          bool* out_cache_hit) {
    ShaderCrossOptions opts{};
    opts.target = ShaderTargetLanguage::Glsl460;
    ShaderCache& active_cache = cache ? *cache : global_shader_cache();
    auto xres = ShaderCrossCompiler::cross_compile(spv_words, opts, active_cache, out_cache_hit);
    if (!xres) {
        return std::unexpected(xres.error());
    }
    return verify_compile_glsl(xres->reflection.stage, xres->source);
}

Result<RhiFrameStats> GlRhiBackend::render_world(
    const ecs::World& world,
    const assets::AssetRegistry& assets) {
    if (!initialized_ || !make_context_current()) {
        return std::unexpected(make_error(ErrorCode::InvalidArgument, "GlRhiBackend not initialized"));
    }

    const auto t0 = std::chrono::steady_clock::now();
    const uint32_t w = config_.width;
    const uint32_t h = config_.height;

    const bool gpu_timer = gl_.gen_queries && gl_.begin_query && gl_.end_query && gl_.get_query_object_ui64v;
    if (gpu_timer) {
        if (frame_timer_query_ == 0u) gl_.gen_queries(1, &frame_timer_query_);
        gl_.begin_query(gl::kGlTimeElapsed, frame_timer_query_);
    }

    const RhiSceneCameraAndLights sc = extract_rhi_scene_camera_and_lights(world, config_.ambient_color);
    const float aspect = static_cast<float>(w) / static_cast<float>(h);
    const float fov_rad = radians(sc.fov_deg);
    const Vec3 cam_right = normalize(cross(sc.cam_fwd, sc.cam_up));
    const Vec3 cam_up_ortho = normalize(cross(cam_right, sc.cam_fwd));
    const Mat4 view = Mat4::look_at(sc.cam_pos, sc.cam_pos + sc.cam_fwd, sc.cam_up);
    const Mat4 proj = make_perspective_gl(fov_rad, aspect, sc.near_z, sc.far_z);
    const Mat4 view_proj = proj * view;

    // 3-Cascade CSM: Cascade 0 preserves exact Rank 4 golden shadow frustum;
    // Cascades 1 & 2 cover medium/far world extents smoothly.
    const Vec3 sun_l = normalize(-sc.sun_dir);
    const Vec3 sun_up = (std::abs(sun_l.y) > 0.95f) ? Vec3(0.0f, 0.0f, 1.0f) : Vec3(0.0f, 1.0f, 0.0f);
    const float ext0 = std::min(config_.shadow_ortho_half_extent, 32.0f);
    const float csm_extents[kCsmCascades] = {ext0, ext0 * 2.25f, ext0 * 4.5f};
    const Vec3 csm_centers[kCsmCascades] = {
        Vec3(0.0f, 0.0f, 0.0f),
        sc.cam_pos + sc.cam_fwd * 42.0f,
        sc.cam_pos + sc.cam_fwd * 95.0f
    };
    Mat4 light_vp[kCsmCascades];
    for (uint32_t c = 0u; c < kCsmCascades; ++c) {
        const float ext = csm_extents[c];
        const Vec3 center = csm_centers[c];
        const Mat4 lv = Mat4::look_at(center + sun_l * (ext * 1.4f), center, sun_up);
        const Mat4 lp = make_ortho_gl(-ext, ext, -ext, ext, 0.5f, ext * 3.2f);
        light_vp[c] = lp * lv;
    }

    // Determine whether analytical sky dome is active (explicit config or AtmosphereComponent)
    bool enable_atmo = config_.enable_atmosphere;
    float atmo_sun_scale = 1.0f;
    world.each<ecs::AtmosphereComponent>([&](ecs::Entity, const ecs::AtmosphereComponent& atmo) {
        if (atmo.enabled) {
            enable_atmo = true;
            atmo_sun_scale = std::clamp(atmo.sun_illuminance * 0.0625f, 0.25f, 2.5f);
        }
    });

    // Upload std140 SceneBlock UBO once per frame
    GlSceneUbo ubo{};
    std::memcpy(ubo.view_proj, &view_proj.cols[0].x, sizeof(float) * 16u);
    for (uint32_t c = 0u; c < kCsmCascades; ++c) {
        std::memcpy(ubo.light_vp[c], &light_vp[c].cols[0].x, sizeof(float) * 16u);
    }
    ubo.cam_pos_near[0] = sc.cam_pos.x; ubo.cam_pos_near[1] = sc.cam_pos.y;
    ubo.cam_pos_near[2] = sc.cam_pos.z; ubo.cam_pos_near[3] = sc.near_z;
    ubo.cam_fwd_aspect[0] = sc.cam_fwd.x; ubo.cam_fwd_aspect[1] = sc.cam_fwd.y;
    ubo.cam_fwd_aspect[2] = sc.cam_fwd.z; ubo.cam_fwd_aspect[3] = aspect;
    ubo.cam_right_tan[0] = cam_right.x; ubo.cam_right_tan[1] = cam_right.y;
    ubo.cam_right_tan[2] = cam_right.z; ubo.cam_right_tan[3] = std::tan(fov_rad * 0.5f);
    ubo.cam_up_far[0] = cam_up_ortho.x; ubo.cam_up_far[1] = cam_up_ortho.y;
    ubo.cam_up_far[2] = cam_up_ortho.z; ubo.cam_up_far[3] = sc.far_z;
    ubo.sun_dir_int[0] = sc.sun_dir.x; ubo.sun_dir_int[1] = sc.sun_dir.y;
    ubo.sun_dir_int[2] = sc.sun_dir.z; ubo.sun_dir_int[3] = sc.sun_intensity;
    ubo.sun_color_bias[0] = sc.sun_color.x; ubo.sun_color_bias[1] = sc.sun_color.y;
    ubo.sun_color_bias[2] = sc.sun_color.z; ubo.sun_color_bias[3] = config_.shadow_bias;
    ubo.ambient_inv_res[0] = sc.ambient_color.x; ubo.ambient_inv_res[1] = sc.ambient_color.y;
    ubo.ambient_inv_res[2] = sc.ambient_color.z; ubo.ambient_inv_res[3] = 1.0f / static_cast<float>(shadow_size_);
    ubo.fog_color_density[0] = sc.fog_color.x; ubo.fog_color_density[1] = sc.fog_color.y;
    ubo.fog_color_density[2] = sc.fog_color.z; ubo.fog_color_density[3] = sc.fog_density;
    ubo.fog_params[0] = sc.fog_height_falloff; ubo.fog_params[1] = sc.fog_start;

    const Float3 sky_zenith = sc.fog_density > 0.0f
        ? Float3{sc.fog_color.x * 0.12f, sc.fog_color.y * 0.16f, sc.fog_color.z * 0.24f}
        : Float3{0.04f, 0.06f, 0.10f};
    const Float3 sky_horizon = sc.fog_density > 0.0f
        ? Float3{sc.fog_color.x * 0.32f, sc.fog_color.y * 0.38f, sc.fog_color.z * 0.48f}
        : Float3{0.04f, 0.06f, 0.10f};
    ubo.sky_zenith_atmo[0] = sky_zenith.x; ubo.sky_zenith_atmo[1] = sky_zenith.y;
    ubo.sky_zenith_atmo[2] = sky_zenith.z; ubo.sky_zenith_atmo[3] = enable_atmo ? 1.0f : 0.0f;
    ubo.sky_horizon_sun[0] = sky_horizon.x; ubo.sky_horizon_sun[1] = sky_horizon.y;
    ubo.sky_horizon_sun[2] = sky_horizon.z; ubo.sky_horizon_sun[3] = atmo_sun_scale;

    const int32_t pt_count = static_cast<int32_t>(std::min<size_t>(sc.point_lights.size(), 16u));
    const int32_t sp_count = static_cast<int32_t>(std::min<size_t>(sc.spot_lights.size(), 8u));
    ubo.counts_flags[0] = pt_count;
    ubo.counts_flags[1] = sp_count;
    ubo.counts_flags[2] = static_cast<int32_t>(debug_view_mode_);
    ubo.counts_flags[3] = sc.sun_cast_shadows ? 1 : 0;

    for (int32_t i = 0; i < pt_count; ++i) {
        const auto& pl = sc.point_lights[static_cast<size_t>(i)];
        ubo.point_pos_range[i][0] = pl.position.x; ubo.point_pos_range[i][1] = pl.position.y;
        ubo.point_pos_range[i][2] = pl.position.z; ubo.point_pos_range[i][3] = pl.range;
        ubo.point_col_int[i][0] = pl.color.x; ubo.point_col_int[i][1] = pl.color.y;
        ubo.point_col_int[i][2] = pl.color.z; ubo.point_col_int[i][3] = pl.intensity;
    }
    for (int32_t i = 0; i < sp_count; ++i) {
        const auto& sl = sc.spot_lights[static_cast<size_t>(i)];
        ubo.spot_pos_range[i][0] = sl.position.x; ubo.spot_pos_range[i][1] = sl.position.y;
        ubo.spot_pos_range[i][2] = sl.position.z; ubo.spot_pos_range[i][3] = sl.range;
        ubo.spot_dir_inner[i][0] = sl.direction.x; ubo.spot_dir_inner[i][1] = sl.direction.y;
        ubo.spot_dir_inner[i][2] = sl.direction.z; ubo.spot_dir_inner[i][3] = sl.inner_cos;
        ubo.spot_col_outer[i][0] = sl.color.x; ubo.spot_col_outer[i][1] = sl.color.y;
        ubo.spot_col_outer[i][2] = sl.color.z; ubo.spot_col_outer[i][3] = sl.outer_cos;
        ubo.spot_int_pad[i][0] = sl.intensity;
    }

    gl_.bind_buffer(gl::kGlUniformBuffer, scene_ubo_);
    gl_.buffer_sub_data(gl::kGlUniformBuffer, 0, static_cast<gl::GLsizeiptr>(sizeof(GlSceneUbo)), &ubo);
    gl_.bind_buffer_base(gl::kGlUniformBuffer, 0u, scene_ubo_);
    gl_.bind_buffer(gl::kGlUniformBuffer, 0u);

    // Track entities overridden by explicit skinned-mesh overlays to avoid duplicate static draws
    std::unordered_set<uint64_t> skinned_override_entities;
    for (const auto& sm : skinned_meshes_) {
        if (sm.entity_packed_id != 0ULL && !sm.rest_vertices.empty() && !sm.indices.empty()) {
            skinned_override_entities.insert(sm.entity_packed_id);
        }
    }

    struct GlDrawItem {
        const GlMesh* mesh = nullptr;
        Mat4 model{Mat4::identity()};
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
        bool has_albedo_tex = false;
        bool has_normal_tex = false;
        bool has_orm_tex = false;
        bool has_emissive_tex = false;
        gl::GLuint albedo_tex = 0u;
        gl::GLuint normal_tex = 0u;
        gl::GLuint orm_tex = 0u;
        gl::GLuint emissive_tex = 0u;
        float dist_sq = 0.0f;
    };

    auto populate_material = [&](GlDrawItem& item, const ecs::MaterialComponent* mc) {
        item.albedo_tex = default_white_tex_;
        item.normal_tex = default_normal_tex_;
        item.orm_tex = default_orm_tex_;
        item.emissive_tex = default_black_tex_;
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
        if (mc->albedo_tex_id != 0u) {
            item.albedo_tex = ensure_texture(mc->albedo_tex_id, assets, false);
            item.has_albedo_tex = (item.albedo_tex != default_white_tex_);
        }
        if (config_.enable_pbr_maps && mc->normal_tex_id != 0u) {
            const gl::GLuint nt = ensure_texture(mc->normal_tex_id, assets, true);
            if (nt != default_white_tex_) {
                item.normal_tex = nt;
                item.has_normal_tex = true;
            }
        }
        if (config_.enable_pbr_maps && mc->orm_tex_id != 0u) {
            const gl::GLuint ot = ensure_texture(mc->orm_tex_id, assets, true);
            if (ot != default_white_tex_) {
                item.orm_tex = ot;
                item.has_orm_tex = true;
            }
        }
        if (config_.enable_pbr_maps && mc->emissive_tex_id != 0u) {
            const gl::GLuint et = ensure_texture(mc->emissive_tex_id, assets, false);
            if (et != default_white_tex_) {
                item.emissive_tex = et;
                item.has_emissive_tex = true;
            }
        }
    };

    std::vector<GlDrawItem> opaque_draws;
    std::vector<GlDrawItem> blend_draws;
    uint32_t total_instances = 0u;

    world.each<ecs::TransformComponent, ecs::MeshRendererComponent>(
        [&](ecs::Entity e, const ecs::TransformComponent& tf, const ecs::MeshRendererComponent& mr) {
            if (!mr.visible) return;
            if (skinned_override_entities.contains(e.packed())) return;
            const GlMesh* gm = ensure_mesh(mr.mesh_asset_id, assets);
            if (!gm || gm->index_count == 0u) return;
            ++total_instances;

            const Mat4 wm = tf.dirty
                ? Mat4::trs(Vec3(tf.position), tf.rotation, Vec3(tf.scale))
                : tf.world_matrix;

            GlDrawItem item{};
            item.mesh = gm;
            item.model = wm;
            item.cast_shadows = mr.cast_shadows;
            populate_material(item, world.get<ecs::MaterialComponent>(e));
            const Vec3 diff = wm.cols[3].xyz() - sc.cam_pos;
            item.dist_sq = dot(diff, diff);
            if (item.alpha_mode == static_cast<uint8_t>(ecs::AlphaMode::Blend)) {
                blend_draws.push_back(item);
            } else {
                opaque_draws.push_back(item);
            }
        });

    // Procedural / painted FoliageComponent instances
    world.each<ecs::TransformComponent, ecs::FoliageComponent>(
        [&](ecs::Entity, const ecs::TransformComponent&, const ecs::FoliageComponent& fc) {
            if (!fc.visible) return;
            auto fdata = terrain::foliage_data_from_component(fc);
            if (!fdata) return;
            for (const terrain::FoliageLayerInstances& layer : fdata->layers()) {
                if (!layer.desc.visible || layer.instances.empty()) continue;
                const GlMesh* gm = ensure_mesh(layer.desc.mesh_asset_id, assets);
                if (!gm || gm->index_count == 0u) continue;
                const gl::GLuint tex = (layer.desc.albedo_tex_id != 0u)
                    ? ensure_texture(layer.desc.albedo_tex_id, assets, false)
                    : default_white_tex_;
                const bool has_tex = (tex != default_white_tex_);
                const float cull_d = std::max(1.0f, layer.desc.cull_distance_m * std::max(0.1f, fc.global_cull_scale));
                const float cull_d2 = cull_d * cull_d;
                for (const terrain::FoliageInstance& inst : layer.instances) {
                    const Vec3 d = Vec3(inst.position) - sc.cam_pos;
                    const float d2 = dot(d, d);
                    if (d2 > cull_d2) continue;
                    ++total_instances;
                    GlDrawItem item{};
                    item.mesh = gm;
                    item.model = inst.model_matrix();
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
                    item.alpha_mode = (layer.desc.alpha_cutoff > 0.0f && has_tex)
                        ? static_cast<uint8_t>(ecs::AlphaMode::Mask)
                        : static_cast<uint8_t>(ecs::AlphaMode::Opaque);
                    item.alpha_cutoff = std::clamp(layer.desc.alpha_cutoff, 0.0f, 1.0f);
                    item.cast_shadows = fc.cast_shadows && layer.desc.cast_shadows;
                    item.double_sided = layer.desc.double_sided;
                    item.albedo_tex = tex;
                    item.normal_tex = default_normal_tex_;
                    item.orm_tex = default_orm_tex_;
                    item.emissive_tex = default_black_tex_;
                    item.has_albedo_tex = has_tex;
                    item.dist_sq = d2;
                    opaque_draws.push_back(item);
                }
            }
        });

    std::sort(blend_draws.begin(), blend_draws.end(),
              [](const GlDrawItem& a, const GlDrawItem& b) { return a.dist_sq > b.dist_sq; });

    // Prepare skinned mesh batch (CPU 4-bone LBS -> dynamic VBO/EBO)
    struct GlSkinnedBatch {
        uint32_t index_offset = 0u;
        uint32_t index_count = 0u;
        GlDrawItem draw{};
    };
    std::vector<assets::PackedVertex> skinned_cpu_verts;
    std::vector<uint32_t> skinned_cpu_indices;
    std::vector<GlSkinnedBatch> skinned_batches;

    if (!skinned_meshes_.empty()) {
        std::vector<assets::PackedVertex> local_verts;
        for (const RhiSkinnedMeshOverlay& sm : skinned_meshes_) {
            if (sm.rest_vertices.empty() || sm.indices.empty()) continue;
            skin_vertices_lbs(sm.rest_vertices, sm.bone_matrices, local_verts);
            const uint32_t vbase = static_cast<uint32_t>(skinned_cpu_verts.size());
            const uint32_t ibase = static_cast<uint32_t>(skinned_cpu_indices.size());
            const size_t local_count = local_verts.size();
            skinned_cpu_verts.insert(skinned_cpu_verts.end(), local_verts.begin(), local_verts.end());
            skinned_cpu_indices.reserve(skinned_cpu_indices.size() + sm.indices.size());
            for (size_t t = 0u; t + 2u < sm.indices.size(); t += 3u) {
                const uint32_t i0 = sm.indices[t];
                const uint32_t i1 = sm.indices[t + 1u];
                const uint32_t i2 = sm.indices[t + 2u];
                if (i0 >= local_count || i1 >= local_count || i2 >= local_count) continue;
                skinned_cpu_indices.push_back(vbase + i0);
                skinned_cpu_indices.push_back(vbase + i1);
                skinned_cpu_indices.push_back(vbase + i2);
            }
            const uint32_t emitted_indices = static_cast<uint32_t>(skinned_cpu_indices.size()) - ibase;
            if (emitted_indices == 0u) continue;

            GlSkinnedBatch batch{};
            batch.index_offset = ibase;
            batch.index_count = emitted_indices;
            batch.draw.model = Mat4::identity();
            batch.draw.cast_shadows = true;
            const ecs::Entity e{static_cast<uint32_t>(sm.entity_packed_id & 0xFFFFFFFFULL),
                                static_cast<uint32_t>(sm.entity_packed_id >> 32u)};
            if (sm.entity_packed_id != 0ULL && world.is_alive(e)) {
                if (const auto* tf = world.get<ecs::TransformComponent>(e)) {
                    batch.draw.model = tf->dirty
                        ? Mat4::trs(Vec3(tf->position), tf->rotation, Vec3(tf->scale))
                        : tf->world_matrix;
                }
                if (const auto* mr = world.get<ecs::MeshRendererComponent>(e)) {
                    batch.draw.cast_shadows = mr->cast_shadows;
                }
                populate_material(batch.draw, world.get<ecs::MaterialComponent>(e));
            } else {
                populate_material(batch.draw, nullptr);
            }
            skinned_batches.push_back(batch);
            ++total_instances;
        }

        if (!skinned_batches.empty()) {
            if (skinned_vao_ == 0u) {
                gl_.gen_vertex_arrays(1, &skinned_vao_);
                gl_.gen_buffers(1, &skinned_vbo_);
                gl_.gen_buffers(1, &skinned_ebo_);
                gl_.bind_vertex_array(skinned_vao_);
                gl_.bind_buffer(gl::kGlArrayBuffer, skinned_vbo_);
                gl_.bind_buffer(gl::kGlElementArrayBuffer, skinned_ebo_);
                const gl::GLsizei stride = static_cast<gl::GLsizei>(sizeof(assets::PackedVertex));
                gl_.enable_vertex_attrib_array(0u);
                gl_.vertex_attrib_pointer(0u, 3, gl::kGlFloat, gl::kGlFalse, stride, reinterpret_cast<const void*>(0));
                gl_.enable_vertex_attrib_array(1u);
                gl_.vertex_attrib_i_pointer(1u, 1, gl::kGlUnsignedInt, stride, reinterpret_cast<const void*>(12));
                gl_.enable_vertex_attrib_array(2u);
                gl_.vertex_attrib_i_pointer(2u, 1, gl::kGlUnsignedInt, stride, reinterpret_cast<const void*>(16));
                gl_.enable_vertex_attrib_array(3u);
                gl_.vertex_attrib_i_pointer(3u, 1, gl::kGlUnsignedInt, stride, reinterpret_cast<const void*>(20));
                gl_.bind_vertex_array(0u);
            }
            gl_.bind_buffer(gl::kGlArrayBuffer, skinned_vbo_);
            gl_.buffer_data(gl::kGlArrayBuffer,
                            static_cast<gl::GLsizeiptr>(skinned_cpu_verts.size() * sizeof(assets::PackedVertex)),
                            skinned_cpu_verts.data(), gl::kGlDynamicDraw);
            gl_.bind_buffer(gl::kGlElementArrayBuffer, skinned_ebo_);
            gl_.buffer_data(gl::kGlElementArrayBuffer,
                            static_cast<gl::GLsizeiptr>(skinned_cpu_indices.size() * sizeof(uint32_t)),
                            skinned_cpu_indices.data(), gl::kGlDynamicDraw);
        }
    }

    RhiFrameStats stats{};
    stats.total_instances = total_instances;
    stats.active_backend = RhiBackendKind::OpenGL;

    // 1. 3-Cascade CSM Shadow Map Pass
    gl_.bind_framebuffer(gl::kGlFramebuffer, shadow_fbo_);
    gl_.viewport(0, 0, static_cast<gl::GLsizei>(shadow_size_), static_cast<gl::GLsizei>(shadow_size_));
    gl_.enable(gl::kGlDepthTest);
    gl_.depth_mask(gl::kGlTrue);
    gl_.depth_func(gl::kGlLess);
    gl_.disable(gl::kGlBlend);
    gl_.enable(gl::kGlCullFace);
    gl_.cull_face(gl::kGlBack);
    gl_.front_face(gl::kGlCcw);
    gl_.enable(gl::kGlPolygonOffsetFill);
    gl_.polygon_offset(1.5f, 2.0f);
    gl_.clear_depth(1.0);

    for (uint32_t c = 0u; c < kCsmCascades; ++c) {
        gl_.framebuffer_texture_layer(gl::kGlFramebuffer, gl::kGlDepthAttachment,
                                      shadow_tex_, 0, static_cast<gl::GLint>(c));
        gl_.clear(gl::kGlDepthBufferBit);
        if (!sc.sun_cast_shadows) continue;
        gl_.use_program(shadow_prog_);
        for (const GlDrawItem& item : opaque_draws) {
            if (!item.cast_shadows) continue;
            const Mat4 lmvp = light_vp[c] * item.model;
            gl_.uniform_matrix4fv(locs_.shadow_light_mvp, 1, gl::kGlFalse, &lmvp.cols[0].x);
            gl_.bind_vertex_array(item.mesh->vao);
            gl_.draw_elements(gl::kGlTriangles, static_cast<gl::GLsizei>(item.mesh->index_count),
                              gl::kGlUnsignedInt, nullptr);
            if (c == 0u) ++stats.shadow_draws;
        }
        if (!skinned_batches.empty()) {
            gl_.bind_vertex_array(skinned_vao_);
            for (const GlSkinnedBatch& sb : skinned_batches) {
                if (!sb.draw.cast_shadows) continue;
                const Mat4 lmvp = light_vp[c] * sb.draw.model;
                gl_.uniform_matrix4fv(locs_.shadow_light_mvp, 1, gl::kGlFalse, &lmvp.cols[0].x);
                gl_.draw_elements(
                    gl::kGlTriangles,
                    static_cast<gl::GLsizei>(sb.index_count),
                    gl::kGlUnsignedInt,
                    reinterpret_cast<const void*>(static_cast<uintptr_t>(sb.index_offset) * sizeof(uint32_t)));
                if (c == 0u) ++stats.shadow_draws;
            }
        }
    }
    gl_.disable(gl::kGlPolygonOffsetFill);

    // 2. HDR Scene Pass: Sky -> Terrain -> Opaque PBR -> Skinned PBR -> Blend PBR -> Particles
    gl_.bind_framebuffer(gl::kGlFramebuffer, hdr_fbo_);
    gl_.viewport(0, 0, static_cast<gl::GLsizei>(w), static_cast<gl::GLsizei>(h));
    gl_.clear_color(0.0f, 0.0f, 0.0f, 1.0f);
    gl_.clear_depth(1.0);
    gl_.clear(gl::kGlColorBufferBit | gl::kGlDepthBufferBit);

    // 2a. Sky background (legacy studio/fog gradient OR analytical Rayleigh/Mie sky dome + sun disk)
    gl_.disable(gl::kGlDepthTest);
    gl_.depth_mask(gl::kGlFalse);
    gl_.disable(gl::kGlCullFace);
    gl_.use_program(sky_prog_);
    gl_.bind_vertex_array(empty_vao_);
    gl_.draw_arrays(gl::kGlTriangles, 0, 3);

    gl_.enable(gl::kGlDepthTest);
    gl_.depth_mask(gl::kGlTrue);
    gl_.depth_func(gl::kGlLequal);
    gl_.enable(gl::kGlCullFace);
    gl_.cull_face(gl::kGlBack);
    gl_.front_face(gl::kGlCcw);

    gl_.active_texture(gl::kGlTexture0 + 1u);
    gl_.bind_texture(gl::kGlTexture2DArray, shadow_tex_);

    // 2b. TerrainComponent landscapes
    world.each<ecs::TransformComponent, ecs::TerrainComponent>(
        [&](ecs::Entity e, const ecs::TransformComponent& tf, const ecs::TerrainComponent& tc) {
            if (!tc.visible) return;
            auto td = terrain::terrain_data_from_component(tc);
            if (!td || !td->is_valid()) return;

            auto& tm = terrains_[e.packed()];
            if (tm.revision != td->revision() || tm.vao == 0u) {
                if (tm.vao) gl_.delete_vertex_arrays(1, &tm.vao);
                if (tm.vbo) gl_.delete_buffers(1, &tm.vbo);
                if (tm.ebo) gl_.delete_buffers(1, &tm.ebo);
                tm = GlTerrainMesh{};
                tm.revision = td->revision();

                const uint32_t tw = td->width();
                const uint32_t td_d = td->depth();
                const auto& layers = td->layers();
                std::vector<GlTerrainVertex> verts;
                verts.reserve(static_cast<size_t>(tw) * td_d);
                for (uint32_t iz = 0u; iz < td_d; ++iz) {
                    for (uint32_t ix = 0u; ix < tw; ++ix) {
                        const Vec3 p = td->vertex_local_pos(ix, iz);
                        const Vec3 n = td->vertex_normal(ix, iz);
                        const Float4 sp = td->splat_at(ix, iz);
                        GlTerrainVertex v{};
                        v.pos[0] = p.x; v.pos[1] = p.y; v.pos[2] = p.z;
                        v.normal[0] = n.x; v.normal[1] = n.y; v.normal[2] = n.z;
                        v.albedo[0] = layers[0].albedo.x * sp.x + layers[1].albedo.x * sp.y +
                                      layers[2].albedo.x * sp.z + layers[3].albedo.x * sp.w;
                        v.albedo[1] = layers[0].albedo.y * sp.x + layers[1].albedo.y * sp.y +
                                      layers[2].albedo.y * sp.z + layers[3].albedo.y * sp.w;
                        v.albedo[2] = layers[0].albedo.z * sp.x + layers[1].albedo.z * sp.y +
                                      layers[2].albedo.z * sp.z + layers[3].albedo.z * sp.w;
                        v.rm[0] = layers[0].roughness * sp.x + layers[1].roughness * sp.y +
                                  layers[2].roughness * sp.z + layers[3].roughness * sp.w;
                        v.rm[1] = layers[0].metallic * sp.x + layers[1].metallic * sp.y +
                                  layers[2].metallic * sp.z + layers[3].metallic * sp.w;
                        verts.push_back(v);
                    }
                }
                std::vector<uint32_t> idxs;
                idxs.reserve(static_cast<size_t>(tw - 1u) * (td_d - 1u) * 6u);
                for (uint32_t iz = 0u; iz + 1u < td_d; ++iz) {
                    for (uint32_t ix = 0u; ix + 1u < tw; ++ix) {
                        const uint32_t i00 = iz * tw + ix;
                        const uint32_t i10 = iz * tw + (ix + 1u);
                        const uint32_t i01 = (iz + 1u) * tw + ix;
                        const uint32_t i11 = (iz + 1u) * tw + (ix + 1u);
                        idxs.push_back(i00); idxs.push_back(i01); idxs.push_back(i11);
                        idxs.push_back(i00); idxs.push_back(i11); idxs.push_back(i10);
                    }
                }
                tm.index_count = static_cast<uint32_t>(idxs.size());
                gl_.gen_vertex_arrays(1, &tm.vao);
                gl_.gen_buffers(1, &tm.vbo);
                gl_.gen_buffers(1, &tm.ebo);
                gl_.bind_vertex_array(tm.vao);
                gl_.bind_buffer(gl::kGlArrayBuffer, tm.vbo);
                gl_.buffer_data(gl::kGlArrayBuffer,
                                static_cast<gl::GLsizeiptr>(verts.size() * sizeof(GlTerrainVertex)),
                                verts.data(), gl::kGlStaticDraw);
                gl_.bind_buffer(gl::kGlElementArrayBuffer, tm.ebo);
                gl_.buffer_data(gl::kGlElementArrayBuffer,
                                static_cast<gl::GLsizeiptr>(idxs.size() * sizeof(uint32_t)),
                                idxs.data(), gl::kGlStaticDraw);
                const gl::GLsizei stride = static_cast<gl::GLsizei>(sizeof(GlTerrainVertex));
                gl_.enable_vertex_attrib_array(0u);
                gl_.vertex_attrib_pointer(0u, 3, gl::kGlFloat, gl::kGlFalse, stride, reinterpret_cast<const void*>(0));
                gl_.enable_vertex_attrib_array(1u);
                gl_.vertex_attrib_pointer(1u, 3, gl::kGlFloat, gl::kGlFalse, stride, reinterpret_cast<const void*>(12));
                gl_.enable_vertex_attrib_array(2u);
                gl_.vertex_attrib_pointer(2u, 3, gl::kGlFloat, gl::kGlFalse, stride, reinterpret_cast<const void*>(24));
                gl_.enable_vertex_attrib_array(3u);
                gl_.vertex_attrib_pointer(3u, 2, gl::kGlFloat, gl::kGlFalse, stride, reinterpret_cast<const void*>(36));
                gl_.bind_vertex_array(0u);
            }

            gl_.use_program(terrain_prog_);
            gl_.uniform_3f(locs_.terrain_offset, tf.position.x, tf.position.y, tf.position.z);
            gl_.bind_vertex_array(tm.vao);
            gl_.draw_elements(gl::kGlTriangles, static_cast<gl::GLsizei>(tm.index_count), gl::kGlUnsignedInt, nullptr);
            ++stats.visible_draws;
            stats.triangles_rendered += tm.index_count / 3u;
        });

    // 2c. PBR Scene Meshes (Opaque + Mask, Skinned, then Blend)
    gl_.use_program(pbr_prog_);

    auto bind_pbr_item_uniforms = [&](const GlDrawItem& item) {
        float nmat[9]{};
        compute_gl_normal_mat3_col_major(item.model, nmat);
        gl_.uniform_matrix4fv(locs_.pbr_model, 1, gl::kGlFalse, &item.model.cols[0].x);
        gl_.uniform_matrix3fv(locs_.pbr_normal_mat, 1, gl::kGlFalse, nmat);
        gl_.uniform_4f(locs_.pbr_base_color, item.base_color.x, item.base_color.y, item.base_color.z, item.base_color.w);
        gl_.uniform_4f(locs_.pbr_params, item.metallic, item.roughness, item.emissive, item.alpha_cutoff);
        gl_.uniform_4f(locs_.pbr_emissive_color,
                       item.emissive_color.x, item.emissive_color.y, item.emissive_color.z,
                       item.has_emissive_color ? 1.0f : 0.0f);
        gl_.uniform_4i(locs_.pbr_tex_flags,
                       item.has_albedo_tex ? 1 : 0,
                       item.has_normal_tex ? 1 : 0,
                       item.has_orm_tex ? 1 : 0,
                       item.has_emissive_tex ? 1 : 0);
        gl_.uniform_1i(locs_.pbr_alpha_mode, static_cast<gl::GLint>(item.alpha_mode));

        gl_.active_texture(gl::kGlTexture0);
        gl_.bind_texture(gl::kGlTexture2D, item.albedo_tex);
        gl_.active_texture(gl::kGlTexture0 + 2u);
        gl_.bind_texture(gl::kGlTexture2D, item.normal_tex);
        gl_.active_texture(gl::kGlTexture0 + 3u);
        gl_.bind_texture(gl::kGlTexture2D, item.orm_tex);
        gl_.active_texture(gl::kGlTexture0 + 4u);
        gl_.bind_texture(gl::kGlTexture2D, item.emissive_tex);
    };

    auto submit_draw = [&](const GlDrawItem& item) {
        bind_pbr_item_uniforms(item);
        gl_.bind_vertex_array(item.mesh->vao);
        gl_.draw_elements(gl::kGlTriangles, static_cast<gl::GLsizei>(item.mesh->index_count),
                          gl::kGlUnsignedInt, nullptr);
        ++stats.visible_draws;
        stats.triangles_rendered += item.mesh->index_count / 3u;
    };

    for (const GlDrawItem& item : opaque_draws) {
        if (item.double_sided || item.alpha_mode == static_cast<uint8_t>(ecs::AlphaMode::Mask)) {
            gl_.disable(gl::kGlCullFace);
        } else {
            gl_.enable(gl::kGlCullFace);
        }
        submit_draw(item);
    }

    // 2d. Skinned Mesh Pass (4-bone LBS deformed geometry)
    if (!skinned_batches.empty()) {
        gl_.enable(gl::kGlCullFace);
        gl_.bind_vertex_array(skinned_vao_);
        for (const GlSkinnedBatch& sb : skinned_batches) {
            bind_pbr_item_uniforms(sb.draw);
            gl_.draw_elements(
                gl::kGlTriangles,
                static_cast<gl::GLsizei>(sb.index_count),
                gl::kGlUnsignedInt,
                reinterpret_cast<const void*>(static_cast<uintptr_t>(sb.index_offset) * sizeof(uint32_t)));
            ++stats.visible_draws;
            stats.triangles_rendered += sb.index_count / 3u;
        }
        gl_.bind_vertex_array(0u);
    }

    if (!blend_draws.empty()) {
        gl_.enable(gl::kGlBlend);
        gl_.blend_func(gl::kGlSrcAlpha, gl::kGlOneMinusSrcAlpha);
        gl_.depth_mask(gl::kGlFalse);
        gl_.disable(gl::kGlCullFace);
        for (const GlDrawItem& item : blend_draws) {
            submit_draw(item);
        }
        gl_.depth_mask(gl::kGlTrue);
        gl_.disable(gl::kGlBlend);
    }

    // 2e. Camera-facing Billboard Particle Pass (submitted via set_particles)
    std::vector<RhiParticleBillboard> all_particles;
    if (!particles_.empty()) {
        all_particles.assign(particles_.begin(), particles_.end());
    }

    if (!all_particles.empty() && debug_view_mode_ == DebugViewMode::Lit) {
        if (particle_vao_ == 0u) {
            gl_.gen_vertex_arrays(1, &particle_vao_);
            gl_.gen_buffers(1, &particle_vbo_);
            gl_.bind_vertex_array(particle_vao_);
            gl_.bind_buffer(gl::kGlArrayBuffer, particle_vbo_);
            const gl::GLsizei stride = static_cast<gl::GLsizei>(sizeof(GlParticleVertex));
            gl_.enable_vertex_attrib_array(0u);
            gl_.vertex_attrib_pointer(0u, 3, gl::kGlFloat, gl::kGlFalse, stride, reinterpret_cast<const void*>(0));
            gl_.enable_vertex_attrib_array(1u);
            gl_.vertex_attrib_pointer(1u, 2, gl::kGlFloat, gl::kGlFalse, stride, reinterpret_cast<const void*>(12));
            gl_.enable_vertex_attrib_array(2u);
            gl_.vertex_attrib_pointer(2u, 4, gl::kGlFloat, gl::kGlFalse, stride, reinterpret_cast<const void*>(20));
            gl_.enable_vertex_attrib_array(3u);
            gl_.vertex_attrib_pointer(3u, 2, gl::kGlFloat, gl::kGlFalse, stride, reinterpret_cast<const void*>(36));
            gl_.bind_vertex_array(0u);
        }

        // Back-to-front sort for clean alpha-blended particles
        std::sort(all_particles.begin(), all_particles.end(),
                  [&](const RhiParticleBillboard& a, const RhiParticleBillboard& b) {
                      const Vec3 da = Vec3(a.position) - sc.cam_pos;
                      const Vec3 db = Vec3(b.position) - sc.cam_pos;
                      return dot(da, da) > dot(db, db);
                  });

        static constexpr float kQuadCorners[6][2] = {
            {-0.5f, -0.5f}, { 0.5f, -0.5f}, { 0.5f,  0.5f},
            {-0.5f, -0.5f}, { 0.5f,  0.5f}, {-0.5f,  0.5f}
        };

        std::vector<GlParticleVertex> pverts;
        pverts.reserve(all_particles.size() * 6u);
        for (const RhiParticleBillboard& p : all_particles) {
            for (int k = 0; k < 6; ++k) {
                GlParticleVertex pv{};
                pv.center[0] = p.position.x; pv.center[1] = p.position.y; pv.center[2] = p.position.z;
                pv.corner[0] = kQuadCorners[k][0]; pv.corner[1] = kQuadCorners[k][1];
                pv.color[0] = p.color.x; pv.color[1] = p.color.y; pv.color[2] = p.color.z; pv.color[3] = p.color.w;
                pv.size_rot[0] = p.size; pv.size_rot[1] = p.rotation_rad;
                pverts.push_back(pv);
            }
        }

        gl_.bind_vertex_array(particle_vao_);
        gl_.bind_buffer(gl::kGlArrayBuffer, particle_vbo_);
        gl_.buffer_data(gl::kGlArrayBuffer,
                        static_cast<gl::GLsizeiptr>(pverts.size() * sizeof(GlParticleVertex)),
                        pverts.data(), gl::kGlDynamicDraw);

        gl_.enable(gl::kGlDepthTest);
        gl_.depth_mask(gl::kGlFalse);
        gl_.disable(gl::kGlCullFace);
        gl_.enable(gl::kGlBlend);
        gl_.use_program(particle_prog_);
        gl_.uniform_matrix4fv(locs_.particle_vp, 1, gl::kGlFalse, &view_proj.cols[0].x);
        gl_.uniform_3f(locs_.particle_cam_right, cam_right.x, cam_right.y, cam_right.z);
        gl_.uniform_3f(locs_.particle_cam_up, cam_up_ortho.x, cam_up_ortho.y, cam_up_ortho.z);
        gl_.active_texture(gl::kGlTexture0);

        // Batch contiguous runs with identical (additive, texture_id)
        size_t start = 0u;
        while (start < all_particles.size()) {
            const bool additive = all_particles[start].additive;
            const uint64_t tex_id = all_particles[start].texture_id;
            size_t end = start + 1u;
            while (end < all_particles.size() &&
                   all_particles[end].additive == additive &&
                   all_particles[end].texture_id == tex_id) {
                ++end;
            }
            gl_.blend_func(gl::kGlSrcAlpha, additive ? gl::kGlOne : gl::kGlOneMinusSrcAlpha);
            const gl::GLuint ptex = (tex_id != 0ULL) ? ensure_texture(tex_id, assets, false) : default_white_tex_;
            const bool use_tex = (tex_id != 0ULL && ptex != default_white_tex_);
            gl_.bind_texture(gl::kGlTexture2D, ptex);
            gl_.uniform_1i(locs_.particle_use_tex, use_tex ? 1 : 0);
            gl_.draw_arrays(gl::kGlTriangles,
                            static_cast<gl::GLint>(start * 6u),
                            static_cast<gl::GLsizei>((end - start) * 6u));
            ++stats.visible_draws;
            stats.triangles_rendered += static_cast<uint32_t>((end - start) * 2u);
            start = end;
        }

        gl_.depth_mask(gl::kGlTrue);
        gl_.disable(gl::kGlBlend);
        gl_.bind_vertex_array(0u);
    }

    // 2f. Optional 3-Mip Half-Res Bloom Downsample + Additive Tent Upsample
    const float eff_bloom = (cinematic_post_.active && cinematic_post_.bloom_intensity >= 0.0f)
        ? cinematic_post_.bloom_intensity
        : (config_.enable_bloom ? (config_.bloom_intensity > 0.0f ? config_.bloom_intensity : 0.35f) : 0.0f);

    if (eff_bloom > 1e-4f && debug_view_mode_ == DebugViewMode::Lit) {
        gl_.disable(gl::kGlDepthTest);
        gl_.depth_mask(gl::kGlFalse);
        gl_.disable(gl::kGlCullFace);
        gl_.disable(gl::kGlBlend);
        gl_.bind_vertex_array(empty_vao_);

        // Downsample chain: HDR -> mip 0 (threshold 1.0) -> mip 1 -> mip 2
        gl_.use_program(bloom_down_prog_);
        gl_.active_texture(gl::kGlTexture0);
        gl::GLuint src_tex = hdr_color_tex_;
        uint32_t src_w = w;
        uint32_t src_h = h;
        for (uint32_t m = 0u; m < kBloomMips; ++m) {
            gl_.bind_framebuffer(gl::kGlFramebuffer, bloom_fbo_[m]);
            gl_.viewport(0, 0, static_cast<gl::GLsizei>(bloom_w_[m]), static_cast<gl::GLsizei>(bloom_h_[m]));
            gl_.bind_texture(gl::kGlTexture2D, src_tex);
            gl_.uniform_2f(locs_.bloom_down_texel,
                           1.0f / static_cast<float>(std::max(1u, src_w)),
                           1.0f / static_cast<float>(std::max(1u, src_h)));
            gl_.uniform_1f(locs_.bloom_down_threshold, (m == 0u) ? 1.0f : 0.0f);
            gl_.draw_arrays(gl::kGlTriangles, 0, 3);
            src_tex = bloom_tex_[m];
            src_w = bloom_w_[m];
            src_h = bloom_h_[m];
        }

        // Additive tent upsample: mip 2 -> mip 1 -> mip 0
        gl_.enable(gl::kGlBlend);
        gl_.blend_func(gl::kGlOne, gl::kGlOne);
        gl_.use_program(bloom_up_prog_);
        for (int m = static_cast<int>(kBloomMips) - 1; m > 0; --m) {
            const uint32_t dst_m = static_cast<uint32_t>(m - 1);
            gl_.bind_framebuffer(gl::kGlFramebuffer, bloom_fbo_[dst_m]);
            gl_.viewport(0, 0, static_cast<gl::GLsizei>(bloom_w_[dst_m]), static_cast<gl::GLsizei>(bloom_h_[dst_m]));
            gl_.bind_texture(gl::kGlTexture2D, bloom_tex_[m]);
            gl_.uniform_2f(locs_.bloom_up_texel,
                           1.0f / static_cast<float>(std::max(1u, bloom_w_[m])),
                           1.0f / static_cast<float>(std::max(1u, bloom_h_[m])));
            gl_.draw_arrays(gl::kGlTriangles, 0, 3);
        }
        gl_.disable(gl::kGlBlend);
    }

    // 3. ACES Filmic Tonemap + Bloom Composite + Linear->sRGB pass -> LDR RGBA8 FBO
    gl_.bind_framebuffer(gl::kGlFramebuffer, ldr_fbo_);
    gl_.viewport(0, 0, static_cast<gl::GLsizei>(w), static_cast<gl::GLsizei>(h));
    gl_.disable(gl::kGlDepthTest);
    gl_.disable(gl::kGlCullFace);
    gl_.use_program(tonemap_prog_);
    gl_.active_texture(gl::kGlTexture0);
    gl_.bind_texture(gl::kGlTexture2D, hdr_color_tex_);
    gl_.active_texture(gl::kGlTexture0 + 1u);
    gl_.bind_texture(gl::kGlTexture2D, hdr_depth_tex_);
    gl_.active_texture(gl::kGlTexture0 + 2u);
    gl_.bind_texture(gl::kGlTexture2D, (eff_bloom > 1e-4f) ? bloom_tex_[0] : default_black_tex_);

    const float eff_exposure = (cinematic_post_.active && cinematic_post_.exposure > 0.0f)
        ? cinematic_post_.exposure
        : config_.exposure;
    gl_.uniform_1f(locs_.tonemap_exposure, eff_exposure);
    gl_.uniform_1f(locs_.tonemap_bloom_int, (debug_view_mode_ == DebugViewMode::Lit) ? eff_bloom : 0.0f);
    gl_.uniform_1i(locs_.tonemap_debug_mode, static_cast<gl::GLint>(debug_view_mode_));
    if (cinematic_post_.active) {
        gl_.uniform_4f(locs_.tonemap_dof_params,
                       cinematic_post_.dof_focus_dist, cinematic_post_.dof_aperture,
                       cinematic_post_.dof_focal_length, cinematic_post_.letterbox_aspect);
        gl_.uniform_4f(locs_.tonemap_fade_rgba,
                       cinematic_post_.fade_rgba.x, cinematic_post_.fade_rgba.y,
                       cinematic_post_.fade_rgba.z, cinematic_post_.fade_rgba.w);
    } else {
        gl_.uniform_4f(locs_.tonemap_dof_params, 10.0f, 0.0f, 50.0f, 0.0f);
        gl_.uniform_4f(locs_.tonemap_fade_rgba, 0.0f, 0.0f, 0.0f, 0.0f);
    }
    gl_.uniform_4f(locs_.tonemap_cine_misc,
                   sc.near_z, sc.far_z, static_cast<float>(w), static_cast<float>(h));
    gl_.bind_vertex_array(empty_vao_);
    gl_.draw_arrays(gl::kGlTriangles, 0, 3);

    // 3b. Native GPU OpenGL UI Draw-List Pass (solid, textured, and fwidth SDF glyphs over LDR FBO)
    if (ui_overlay_ != nullptr && !ui_overlay_->commands.empty() &&
        !ui_overlay_->vertices.empty() && !ui_overlay_->indices.empty()) {
        if (ui_vao_ == 0u) {
            gl_.gen_vertex_arrays(1, &ui_vao_);
            gl_.gen_buffers(1, &ui_vbo_);
            gl_.gen_buffers(1, &ui_ebo_);
            gl_.bind_vertex_array(ui_vao_);
            gl_.bind_buffer(gl::kGlArrayBuffer, ui_vbo_);
            gl_.bind_buffer(gl::kGlElementArrayBuffer, ui_ebo_);
            const gl::GLsizei stride = static_cast<gl::GLsizei>(sizeof(RhiUiVertex));
            gl_.enable_vertex_attrib_array(0u);
            gl_.vertex_attrib_pointer(0u, 2, gl::kGlFloat, gl::kGlFalse, stride, reinterpret_cast<const void*>(0));
            gl_.enable_vertex_attrib_array(1u);
            gl_.vertex_attrib_pointer(1u, 2, gl::kGlFloat, gl::kGlFalse, stride, reinterpret_cast<const void*>(8));
            gl_.enable_vertex_attrib_array(2u);
            gl_.vertex_attrib_i_pointer(2u, 1, gl::kGlUnsignedInt, stride, reinterpret_cast<const void*>(16));
            gl_.enable_vertex_attrib_array(3u);
            gl_.vertex_attrib_i_pointer(3u, 1, gl::kGlUnsignedInt, stride, reinterpret_cast<const void*>(20));
            gl_.bind_vertex_array(0u);
        }

        if (!ui_overlay_->sdf_atlas_r8.empty() &&
            ui_overlay_->sdf_width > 0u && ui_overlay_->sdf_height > 0u) {
            const uint64_t fhash = hash_bytes(ui_overlay_->sdf_atlas_r8.data(), ui_overlay_->sdf_atlas_r8.size());
            if (ui_font_tex_ == 0u || ui_font_w_ != ui_overlay_->sdf_width ||
                ui_font_h_ != ui_overlay_->sdf_height || ui_font_hash_ != fhash) {
                if (ui_font_tex_ == 0u) {
                    gl_.gen_textures(1, &ui_font_tex_);
                }
                gl_.bind_texture(gl::kGlTexture2D, ui_font_tex_);
                gl_.pixel_storei(gl::kGlUnpackAlignment, 1);
                gl_.tex_image_2d(gl::kGlTexture2D, 0, static_cast<gl::GLint>(gl::kGlR8),
                                 static_cast<gl::GLsizei>(ui_overlay_->sdf_width),
                                 static_cast<gl::GLsizei>(ui_overlay_->sdf_height),
                                 0, gl::kGlRed, gl::kGlUnsignedByte,
                                 ui_overlay_->sdf_atlas_r8.data());
                gl_.tex_parameteri(gl::kGlTexture2D, gl::kGlTextureMinFilter, static_cast<gl::GLint>(gl::kGlLinear));
                gl_.tex_parameteri(gl::kGlTexture2D, gl::kGlTextureMagFilter, static_cast<gl::GLint>(gl::kGlLinear));
                gl_.tex_parameteri(gl::kGlTexture2D, gl::kGlTextureWrapS, static_cast<gl::GLint>(gl::kGlClampToEdge));
                gl_.tex_parameteri(gl::kGlTexture2D, gl::kGlTextureWrapT, static_cast<gl::GLint>(gl::kGlClampToEdge));
                ui_font_w_ = ui_overlay_->sdf_width;
                ui_font_h_ = ui_overlay_->sdf_height;
                ui_font_hash_ = fhash;
            }
        }

        gl_.bind_vertex_array(ui_vao_);
        gl_.bind_buffer(gl::kGlArrayBuffer, ui_vbo_);
        gl_.buffer_data(gl::kGlArrayBuffer,
                        static_cast<gl::GLsizeiptr>(ui_overlay_->vertices.size() * sizeof(RhiUiVertex)),
                        ui_overlay_->vertices.data(), gl::kGlDynamicDraw);
        gl_.bind_buffer(gl::kGlElementArrayBuffer, ui_ebo_);
        gl_.buffer_data(gl::kGlElementArrayBuffer,
                        static_cast<gl::GLsizeiptr>(ui_overlay_->indices.size() * sizeof(uint32_t)),
                        ui_overlay_->indices.data(), gl::kGlDynamicDraw);

        gl_.enable(gl::kGlBlend);
        gl_.blend_func(gl::kGlSrcAlpha, gl::kGlOneMinusSrcAlpha);
        gl_.enable(gl::kGlScissorTest);
        gl_.use_program(ui_prog_);
        gl_.uniform_2f(locs_.ui_inv_viewport, 1.0f / static_cast<float>(w), 1.0f / static_cast<float>(h));
        gl_.active_texture(gl::kGlTexture0);

        for (const RhiUiDrawCmd& cmd : ui_overlay_->commands) {
            if (cmd.index_count == 0u) continue;
            const int32_t x0 = std::clamp<int32_t>(
                static_cast<int32_t>(std::floor(cmd.clip_x)), 0, static_cast<int32_t>(w));
            const int32_t y0_top = std::clamp<int32_t>(
                static_cast<int32_t>(std::floor(cmd.clip_y)), 0, static_cast<int32_t>(h));
            const int32_t x1 = std::clamp<int32_t>(
                static_cast<int32_t>(std::ceil(cmd.clip_x + cmd.clip_w)), 0, static_cast<int32_t>(w));
            const int32_t y1_top = std::clamp<int32_t>(
                static_cast<int32_t>(std::ceil(cmd.clip_y + cmd.clip_h)), 0, static_cast<int32_t>(h));
            if (x0 >= x1 || y0_top >= y1_top) continue;

            gl_.scissor(x0, static_cast<int32_t>(h) - y1_top, x1 - x0, y1_top - y0_top);
            gl::GLuint bind_tex = default_white_tex_;
            if (cmd.is_sdf && ui_font_tex_ != 0u) {
                bind_tex = ui_font_tex_;
            } else if (cmd.texture_id != 0ULL) {
                bind_tex = ensure_texture(cmd.texture_id, assets, false);
            }
            gl_.bind_texture(gl::kGlTexture2D, bind_tex);
            gl_.draw_elements(
                gl::kGlTriangles,
                static_cast<gl::GLsizei>(cmd.index_count),
                gl::kGlUnsignedInt,
                reinterpret_cast<const void*>(static_cast<uintptr_t>(cmd.index_offset) * sizeof(uint32_t)));
        }

        gl_.disable(gl::kGlScissorTest);
        gl_.disable(gl::kGlBlend);
        gl_.bind_vertex_array(0u);
    }

    if (gpu_timer) {
        gl_.end_query(gl::kGlTimeElapsed);
    }

    // 4. Optional windowed presentation via FBO blit + SDL3 swap
    if (sdl_gl_ctx_ && config_.window) {
        const gl::GLint win_w = static_cast<gl::GLint>(std::max(1u, config_.window->width()));
        const gl::GLint win_h = static_cast<gl::GLint>(std::max(1u, config_.window->height()));
        gl_.bind_framebuffer(gl::kGlReadFramebuffer, ldr_fbo_);
        gl_.bind_framebuffer(gl::kGlDrawFramebuffer, 0u);
        gl_.blit_framebuffer(0, 0, static_cast<gl::GLint>(w), static_cast<gl::GLint>(h),
                             0, 0, win_w, win_h, gl::kGlColorBufferBit, gl::kGlLinear);
        config_.window->swap_gl_buffers();
    }

    gl_.bind_framebuffer(gl::kGlFramebuffer, 0u);
    gl_.finish();

    const auto t1 = std::chrono::steady_clock::now();
    stats.cpu_ms = std::chrono::duration<float, std::milli>(t1 - t0).count();
    if (gpu_timer) {
        gl::GLuint64 elapsed_ns = 0u; // glFinish() above guarantees the result is available
        gl_.get_query_object_ui64v(frame_timer_query_, gl::kGlQueryResult, &elapsed_ns);
        stats.gpu_ms = static_cast<float>(static_cast<double>(elapsed_ns) * 1.0e-6);
    }
    stats.tracked_memory_bytes = tracked_cpu_bytes_;
    return stats;
}

Status GlRhiBackend::readback_rgba8(
    std::vector<uint8_t>& out_rgba8,
    uint32_t& out_width,
    uint32_t& out_height) {
    if (!initialized_ || !readback_scratch_ || !make_context_current()) {
        return std::unexpected(make_error(ErrorCode::InvalidArgument, "GlRhiBackend not initialized"));
    }

    const uint32_t w = config_.width;
    const uint32_t h = config_.height;
    gl_.bind_framebuffer(gl::kGlReadFramebuffer, ldr_fbo_);
    gl_.read_buffer(gl::kGlColorAttachment0);
    gl_.pixel_storei(gl::kGlPackAlignment, 1);
    gl_.read_pixels(0, 0, static_cast<gl::GLsizei>(w), static_cast<gl::GLsizei>(h),
                    gl::kGlRgba, gl::kGlUnsignedByte, readback_scratch_);
    gl_.bind_framebuffer(gl::kGlReadFramebuffer, 0u);

    // Flip OpenGL bottom-up rows to top-down matching Vulkan & Software convention
    out_width = w;
    out_height = h;
    const size_t row_bytes = static_cast<size_t>(w) * 4u;
    out_rgba8.resize(row_bytes * h);
    for (uint32_t y = 0u; y < h; ++y) {
        const uint8_t* src = readback_scratch_ + static_cast<size_t>(h - 1u - y) * row_bytes;
        uint8_t* dst = out_rgba8.data() + static_cast<size_t>(y) * row_bytes;
        std::memcpy(dst, src, row_bytes);
    }
    return {};
}

Status GlRhiBackend::dump_ppm(const std::filesystem::path& out_path) {
    std::vector<uint8_t> rgba;
    uint32_t w = 0u, h = 0u;
    if (auto st = readback_rgba8(rgba, w, h); !st) {
        return st;
    }
    return write_rgba8_ppm(out_path, rgba, w, h);
}

Status GlRhiBackend::dump_png(const std::filesystem::path& out_path) {
    return IRhiDevice::dump_png(out_path);
}

RhiBackendInfo probe_opengl_backend() {
    RhiBackendInfo info{};
    info.kind = RhiBackendKind::OpenGL;
    info.name = "opengl";
    info.compiled_in = true;
    info.caps.backend = RhiBackendKind::OpenGL;

    GlDispatchTable g{};
    std::string ctx_label;
#if defined(_WIN32)
    HeadlessWglContext wgl{};
    if (auto st = wgl.init(); !st) {
        info.runtime_available = false;
        info.detail = st.error().message;
        return info;
    }
    if (auto st = g.load(nullptr, &HeadlessWglContext::get_proc_address); !st) {
        wgl.shutdown();
        info.runtime_available = false;
        info.detail = st.error().message;
        return info;
    }
    ctx_label = std::string(wgl.context_info());
#elif defined(__APPLE__)
    HeadlessCglContext cgl{};
    if (auto st = cgl.init(); !st) {
        info.runtime_available = false;
        info.detail = st.error().message;
        return info;
    }
    if (auto st = g.load(nullptr, nullptr); !st) {
        cgl.shutdown();
        info.runtime_available = false;
        info.detail = st.error().message;
        return info;
    }
    ctx_label = std::string(cgl.context_info());
#else
    EglDispatchTable egl{};
    if (auto st = egl.load(); !st) {
        info.runtime_available = false;
        info.detail = st.error().message;
        return info;
    }
    HeadlessEglContext ctx{};
    if (auto st = ctx.init(egl); !st) {
        info.runtime_available = false;
        info.detail = st.error().message;
        return info;
    }
    if (auto st = g.load(egl.get_proc_address, nullptr); !st) {
        ctx.shutdown();
        info.runtime_available = false;
        info.detail = st.error().message;
        return info;
    }
    ctx_label = std::format("EGL {} Surfaceless", ctx.egl_version_string());
#endif

    info.runtime_available = true;
    info.caps.supports_compute = context_has_compute(g);
    info.caps.supports_headless = true;
    info.caps.supports_shadows = true;
    info.caps.supports_textures = true;
    if (const auto* r = g.get_string(gl::kGlRenderer)) {
        info.caps.device_name = reinterpret_cast<const char*>(r);
    }
    info.caps.hardware_accelerated = !is_software_gl_renderer(info.caps.device_name);
    if (const auto* v = g.get_string(gl::kGlVersion)) {
        info.caps.api_version = reinterpret_cast<const char*>(v);
    }
    if (const auto* sl = g.get_string(gl::kGlShadingLanguageVersion)) {
        info.caps.driver_info = std::string("GLSL ") + reinterpret_cast<const char*>(sl);
    }
    gl::GLint max_tex = 4096;
    g.get_integerv(gl::kGlMaxTextureSize, &max_tex);
    info.caps.max_texture_dim = static_cast<uint32_t>(std::max<gl::GLint>(1024, max_tex));
    info.detail = std::format("{} OpenGL {} ready ({})", ctx_label, info.caps.api_version, info.caps.device_name);
#if defined(_WIN32)
    wgl.shutdown();
#elif defined(__APPLE__)
    cgl.shutdown();
#else
    ctx.shutdown();
#endif
    return info;
}

} // namespace stratum::rhi
