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

namespace stratum::rhi {

namespace {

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

constexpr const char* kSkyFragGlsl = R"GLSL(#version 460 core
in vec2 v_uv;
out vec4 out_hdr;
uniform vec3 u_sky_zenith;
uniform vec3 u_sky_horizon;
void main() {
    // v_uv.y = 1 at top (zenith), 0 at bottom (horizon/ground)
    float t = clamp((1.0 - v_uv.y) * 1.35, 0.0, 1.0);
    vec3 col = mix(u_sky_zenith, u_sky_horizon, t);
    out_hdr = vec4(col, 1.0);
}
)GLSL";

constexpr const char* kPbrVertGlsl = R"GLSL(#version 460 core
layout(location = 0) in vec3 in_pos;
layout(location = 1) in uint in_normal_oct;
layout(location = 2) in uint in_tangent_oct;
layout(location = 3) in uint in_uv_packed;

out vec3 v_world_pos;
out vec3 v_world_normal;
out vec2 v_uv;

uniform mat4 u_model;
uniform mat3 u_normal_mat;
uniform mat4 u_view_proj;

vec3 decode_oct_snorm16x2(uint packed_val) {
    vec2 e = unpackSnorm2x16(packed_val);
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
    v_uv = unpackHalf2x16(in_uv_packed);
    gl_Position = u_view_proj * wp;
}
)GLSL";

constexpr const char* kPbrFragGlsl = R"GLSL(#version 460 core
in vec3 v_world_pos;
in vec3 v_world_normal;
in vec2 v_uv;
out vec4 out_hdr;

uniform vec4 u_base_color;
uniform vec4 u_pbr_params; // x=metallic, y=roughness, z=emissive, w=alpha_cutoff
uniform int u_alpha_mode;  // 0=Opaque, 1=Mask, 2=Blend
uniform int u_use_albedo_tex;
uniform sampler2D u_albedo_tex;
uniform sampler2D u_shadow_map;

uniform mat4 u_light_vp;
uniform vec3 u_cam_pos;
uniform vec4 u_sun_dir_int;     // xyz = sun_dir, w = intensity
uniform vec4 u_sun_color_bias;  // rgb = sun_color, w = bias
uniform vec3 u_ambient_color;
uniform int u_sun_cast_shadows;
uniform float u_shadow_inv_res;
uniform vec4 u_fog_color_density; // rgb = fog_color, w = density
uniform vec4 u_fog_params;        // x = height_falloff, y = start
uniform int u_debug_view_mode;

uniform int u_point_count;
uniform vec4 u_point_pos_range[16];
uniform vec4 u_point_col_int[16];

uniform int u_spot_count;
uniform vec4 u_spot_pos_range[8];
uniform vec4 u_spot_dir_inner[8];
uniform vec4 u_spot_col_outer[8];
uniform float u_spot_int[8];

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

float sample_shadow(vec3 wp, vec3 N, vec3 L) {
    if (u_sun_cast_shadows == 0) return 1.0;
    vec4 lc = u_light_vp * vec4(wp, 1.0);
    if (lc.w <= 0.0) return 1.0;
    vec3 p = (lc.xyz / lc.w) * 0.5 + 0.5;
    if (p.x < 0.0 || p.x > 1.0 || p.y < 0.0 || p.y > 1.0 || p.z < 0.0 || p.z > 1.0) {
        return 1.0;
    }
    float bias = max(u_sun_color_bias.w * (1.0 - max(dot(N, L), 0.0)) * 1.5, u_sun_color_bias.w * 0.35);
    const vec2 offs[4] = vec2[4](
        vec2(-0.5, -0.5), vec2(0.5, -0.5), vec2(-0.5, 0.5), vec2(0.5, 0.5)
    );
    float vis = 0.0;
    for (int i = 0; i < 4; ++i) {
        float d = texture(u_shadow_map, p.xy + offs[i] * u_shadow_inv_res).r;
        vis += (p.z - bias <= d) ? 1.0 : 0.0;
    }
    return vis * 0.25;
}

void main() {
    vec4 tex_col = (u_use_albedo_tex != 0) ? texture(u_albedo_tex, v_uv) : vec4(1.0);
    float alpha = u_base_color.a * tex_col.a;
    if (u_alpha_mode == 1 && alpha < u_pbr_params.w) {
        discard;
    }

    vec3 albedo = u_base_color.rgb * tex_col.rgb;
    float metallic = clamp(u_pbr_params.x, 0.0, 1.0);
    float rough = clamp(u_pbr_params.y, 0.045, 1.0);

    vec3 N = normalize(v_world_normal);
    if (!gl_FrontFacing) N = -N;
    if (u_debug_view_mode != 0) {
        vec3 dbg = vec3(1.0);
        if (u_debug_view_mode == 1) {
            vec3 g = abs(fract(v_world_pos * 2.0 - 0.5) - 0.5) / max(fwidth(v_world_pos * 2.0), vec3(1e-4));
            float line = 1.0 - clamp(min(min(g.x, g.y), g.z), 0.0, 1.0);
            dbg = mix(vec3(0.08, 0.11, 0.16), vec3(0.24, 0.92, 1.0), line);
        } else if (u_debug_view_mode == 2) {
            dbg = N * 0.5 + 0.5;
        } else if (u_debug_view_mode == 3) {
            dbg = vec3(rough);
        } else if (u_debug_view_mode == 4) {
            dbg = mix(vec3(0.06, 0.09, 0.16), vec3(1.0, 0.92, 0.58), metallic);
        } else if (u_debug_view_mode == 5) {
            dbg = pow(clamp(albedo, vec3(0.0), vec3(1.0)), vec3(1.0 / 2.2));
        } else if (u_debug_view_mode == 6) {
            float vz = max(length(u_cam_pos - v_world_pos), 0.1);
            float d = clamp(1.0 - log2(vz / 0.1) / log2(200.0 / 0.1), 0.0, 1.0);
            dbg = vec3(d);
        } else if (u_debug_view_mode == 12) {
            float r_val = clamp(max((u_alpha_mode != 0 ? 0.80 : 0.0), (rough < 0.20 ? 0.35 : 0.0)), 0.0, 1.0);
            dbg = mix(vec3(0.05, 0.14, 0.34), vec3(0.98, 0.30, 0.10), r_val);
        } else if (u_debug_view_mode == 11) {
            float t = clamp(0.32 + (u_use_albedo_tex != 0 ? 0.08 : 0.0)
                            + float(u_point_count + u_spot_count) * 0.05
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
    vec3 V = normalize(u_cam_pos - v_world_pos);
    vec3 L = normalize(-u_sun_dir_int.xyz);

    float shadow = sample_shadow(v_world_pos, N, L);
    vec3 color = eval_direct(N, V, L, albedo, metallic, rough, u_sun_color_bias.rgb * u_sun_dir_int.w) * shadow;

    for (int i = 0; i < u_point_count; ++i) {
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

    for (int i = 0; i < u_spot_count; ++i) {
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
                                     u_spot_col_outer[i].rgb * (u_spot_int[i] * atten));
            }
        }
    }

    float hemi = 0.5 * N.y + 0.5;
    vec3 amb = mix(u_ambient_color * 0.45, u_ambient_color * 1.45, hemi) * albedo * (1.0 - metallic * 0.5);
    color += amb + albedo * u_pbr_params.z;

    if (u_fog_color_density.w > 0.0) {
        float cam_dist = length(v_world_pos - u_cam_pos);
        float fdist = max(0.0, cam_dist - u_fog_params.y);
        float hf = exp(-max(0.0, v_world_pos.y) * u_fog_params.x);
        float fog_t = 1.0 - exp(-fdist * u_fog_color_density.w * 0.45 * hf);
        color = mix(color, u_fog_color_density.rgb, clamp(fog_t, 0.0, 0.85));
    }

    out_hdr = vec4(color, alpha);
}
)GLSL";

constexpr const char* kTerrainVertGlsl = R"GLSL(#version 460 core
layout(location = 0) in vec3 in_pos;
layout(location = 1) in vec3 in_normal;
layout(location = 2) in vec3 in_albedo;
layout(location = 3) in vec2 in_rm;

out vec3 v_world_pos;
out vec3 v_world_normal;
out vec3 v_albedo;
out vec2 v_rm;

uniform vec3 u_offset;
uniform mat4 u_view_proj;

void main() {
    vec3 wp = in_pos + u_offset;
    v_world_pos = wp;
    v_world_normal = normalize(in_normal);
    v_albedo = in_albedo;
    v_rm = in_rm;
    gl_Position = u_view_proj * vec4(wp, 1.0);
}
)GLSL";

constexpr const char* kTerrainFragGlsl = R"GLSL(#version 460 core
in vec3 v_world_pos;
in vec3 v_world_normal;
in vec3 v_albedo;
in vec2 v_rm;
out vec4 out_hdr;

uniform sampler2D u_shadow_map;
uniform mat4 u_light_vp;
uniform vec3 u_cam_pos;
uniform vec4 u_sun_dir_int;
uniform vec4 u_sun_color_bias;
uniform vec3 u_ambient_color;
uniform int u_sun_cast_shadows;
uniform float u_shadow_inv_res;
uniform vec4 u_fog_color_density;
uniform vec4 u_fog_params;
uniform int u_debug_view_mode;

const float PI = 3.14159265359;

void main() {
    vec3 N = normalize(v_world_normal);
    if (u_debug_view_mode != 0) {
        vec3 dbg = vec3(1.0);
        if (u_debug_view_mode == 2) {
            dbg = N * 0.5 + 0.5;
        } else if (u_debug_view_mode == 3) {
            dbg = vec3(v_rm.x);
        } else if (u_debug_view_mode == 4) {
            dbg = mix(vec3(0.06, 0.09, 0.16), vec3(1.0, 0.92, 0.58), v_rm.y);
        } else if (u_debug_view_mode == 5) {
            dbg = pow(clamp(v_albedo, vec3(0.0), vec3(1.0)), vec3(1.0 / 2.2));
        } else if (u_debug_view_mode == 12) {
            dbg = vec3(0.05, 0.14, 0.34);
        } else if (u_debug_view_mode == 11) {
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
    if (u_sun_cast_shadows != 0) {
        vec4 lc = u_light_vp * vec4(v_world_pos, 1.0);
        if (lc.w > 0.0) {
            vec3 p = (lc.xyz / lc.w) * 0.5 + 0.5;
            if (p.x >= 0.0 && p.x <= 1.0 && p.y >= 0.0 && p.y <= 1.0 && p.z >= 0.0 && p.z <= 1.0) {
                float bias = max(u_sun_color_bias.w * (1.0 - ndotl) * 1.5, u_sun_color_bias.w * 0.35);
                float d = texture(u_shadow_map, p.xy).r;
                shadow = (p.z - bias <= d) ? 1.0 : 0.0;
            }
        }
    }

    vec3 direct = (v_albedo / PI) * (u_sun_color_bias.rgb * u_sun_dir_int.w) * ndotl * shadow;
    float hemi = 0.5 * N.y + 0.5;
    vec3 amb = mix(u_ambient_color * 0.45, u_ambient_color * 1.45, hemi) * v_albedo;
    vec3 color = amb + direct;

    if (u_fog_color_density.w > 0.0) {
        float cam_dist = length(v_world_pos - u_cam_pos);
        float fdist = max(0.0, cam_dist - u_fog_params.y);
        float hf = exp(-max(0.0, v_world_pos.y) * u_fog_params.x);
        float fog_t = 1.0 - exp(-fdist * u_fog_color_density.w * 0.45 * hf);
        color = mix(color, u_fog_color_density.rgb, clamp(fog_t, 0.0, 0.85));
    }

    out_hdr = vec4(color, 1.0);
}
)GLSL";

constexpr const char* kTonemapVertGlsl = R"GLSL(#version 460 core
out vec2 v_uv;
void main() {
    vec2 pos = vec2((gl_VertexID == 1) ? 3.0 : -1.0, (gl_VertexID == 2) ? 3.0 : -1.0);
    v_uv = pos * 0.5 + 0.5;
    gl_Position = vec4(pos, 0.0, 1.0);
}
)GLSL";

constexpr const char* kTonemapFragGlsl = R"GLSL(#version 460 core
in vec2 v_uv;
out vec4 out_ldr;

uniform sampler2D u_hdr_tex;
uniform sampler2D u_depth_tex;
uniform float u_exposure;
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
    // Mesa llvmpipe on headless Ubuntu 24.04 may expose OpenGL 4.5 Core (GLSL 450)
    // while Stratum shaders target #version 460 core without using 460-only syntax.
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
    // Adjugate transpose of upper-left 3x3 stored column-major for glUniformMatrix3fv(..., GL_FALSE, ...)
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

    // Column 0 = (c00, c10, c20), Column 1 = (c01, c11, c21), Column 2 = (c02, c12, c22)
    out_col_major[0] = c00 * s; out_col_major[1] = c10 * s; out_col_major[2] = c20 * s;
    out_col_major[3] = c01 * s; out_col_major[4] = c11 * s; out_col_major[5] = c21 * s;
    out_col_major[6] = c02 * s; out_col_major[7] = c12 * s; out_col_major[8] = c22 * s;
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
    return false;
}

Status GlRhiBackend::create_shaders() {
    auto s0 = link_gl_program(gl_, kShadowVertGlsl, kShadowFragGlsl);
    if (!s0) return std::unexpected(s0.error());
    shadow_prog_ = *s0;

    auto s1 = link_gl_program(gl_, kSkyVertGlsl, kSkyFragGlsl);
    if (!s1) return std::unexpected(s1.error());
    sky_prog_ = *s1;

    auto s2 = link_gl_program(gl_, kPbrVertGlsl, kPbrFragGlsl);
    if (!s2) return std::unexpected(s2.error());
    pbr_prog_ = *s2;

    auto s3 = link_gl_program(gl_, kTerrainVertGlsl, kTerrainFragGlsl);
    if (!s3) return std::unexpected(s3.error());
    terrain_prog_ = *s3;

    auto s4 = link_gl_program(gl_, kTonemapVertGlsl, kTonemapFragGlsl);
    if (!s4) return std::unexpected(s4.error());
    tonemap_prog_ = *s4;

    auto s5 = link_gl_program(gl_, kUiVertGlsl, kUiFragGlsl);
    if (!s5) return std::unexpected(s5.error());
    ui_prog_ = *s5;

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
    del(tonemap_prog_);
    del(ui_prog_);
}

Status GlRhiBackend::create_framebuffers(uint32_t width, uint32_t height, uint32_t shadow_size) {
    destroy_framebuffers();
    shadow_size_ = shadow_size;

    // 1. Shadow depth FBO
    gl_.gen_textures(1, &shadow_tex_);
    gl_.bind_texture(gl::kGlTexture2D, shadow_tex_);
    gl_.tex_image_2d(gl::kGlTexture2D, 0, static_cast<gl::GLint>(gl::kGlDepthComponent32f),
                     static_cast<gl::GLsizei>(shadow_size_), static_cast<gl::GLsizei>(shadow_size_),
                     0, gl::kGlDepthComponent, gl::kGlFloat, nullptr);
    gl_.tex_parameteri(gl::kGlTexture2D, gl::kGlTextureMinFilter, static_cast<gl::GLint>(gl::kGlNearest));
    gl_.tex_parameteri(gl::kGlTexture2D, gl::kGlTextureMagFilter, static_cast<gl::GLint>(gl::kGlNearest));
    gl_.tex_parameteri(gl::kGlTexture2D, gl::kGlTextureWrapS, static_cast<gl::GLint>(gl::kGlClampToBorder));
    gl_.tex_parameteri(gl::kGlTexture2D, gl::kGlTextureWrapT, static_cast<gl::GLint>(gl::kGlClampToBorder));
    const float border_white[4] = {1.0f, 1.0f, 1.0f, 1.0f};
    gl_.tex_parameterfv(gl::kGlTexture2D, gl::kGlTextureBorderColor, border_white);

    gl_.gen_framebuffers(1, &shadow_fbo_);
    gl_.bind_framebuffer(gl::kGlFramebuffer, shadow_fbo_);
    gl_.framebuffer_texture_2d(gl::kGlFramebuffer, gl::kGlDepthAttachment, gl::kGlTexture2D, shadow_tex_, 0);
    gl_.draw_buffer(gl::kGlNone);
    gl_.read_buffer(gl::kGlNone);
    if (gl_.check_framebuffer_status(gl::kGlFramebuffer) != gl::kGlFramebufferComplete) {
        return std::unexpected(make_error(ErrorCode::Internal, "OpenGL shadow FBO incomplete"));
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

    // 3. LDR Color (RGBA8) FBO for ACES tonemapped output & glReadPixels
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
}

Status GlRhiBackend::create_default_textures() {
    gl_.gen_textures(1, &default_white_tex_);
    gl_.bind_texture(gl::kGlTexture2D, default_white_tex_);
    const uint8_t white[4] = {255u, 255u, 255u, 255u};
    gl_.tex_image_2d(gl::kGlTexture2D, 0, static_cast<gl::GLint>(gl::kGlRgba8),
                     1, 1, 0, gl::kGlRgba, gl::kGlUnsignedByte, white);
    gl_.tex_parameteri(gl::kGlTexture2D, gl::kGlTextureMinFilter, static_cast<gl::GLint>(gl::kGlNearest));
    gl_.tex_parameteri(gl::kGlTexture2D, gl::kGlTextureMagFilter, static_cast<gl::GLint>(gl::kGlNearest));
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

    if (default_white_tex_ && gl_.delete_textures) {
        gl_.delete_textures(1, &default_white_tex_);
        default_white_tex_ = 0u;
    }
    if (ui_font_tex_ && gl_.delete_textures) {
        gl_.delete_textures(1, &ui_font_tex_);
        ui_font_tex_ = 0u;
    }
    ui_font_w_ = 0u;
    ui_font_h_ = 0u;
    ui_font_hash_ = 0ULL;
    if (ui_vao_ && gl_.delete_vertex_arrays) {
        gl_.delete_vertex_arrays(1, &ui_vao_);
        ui_vao_ = 0u;
    }
    if (ui_vbo_ && gl_.delete_buffers) {
        gl_.delete_buffers(1, &ui_vbo_);
        ui_vbo_ = 0u;
    }
    if (ui_ebo_ && gl_.delete_buffers) {
        gl_.delete_buffers(1, &ui_ebo_);
        ui_ebo_ = 0u;
    }
    if (empty_vao_ && gl_.delete_vertex_arrays) {
        gl_.delete_vertex_arrays(1, &empty_vao_);
        empty_vao_ = 0u;
    }
}

Status GlRhiBackend::init(const RhiDeviceConfig& config) {
    shutdown();
    if (config.width == 0u || config.height == 0u) {
        return std::unexpected(make_error(ErrorCode::InvalidArgument, "GlRhiBackend dimensions must be non-zero"));
    }
    config_ = config;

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
    } else {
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
    }

    gl_.gen_vertex_arrays(1, &empty_vao_);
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
        if (!headless_egl_.egl_version_string().empty()) {
            caps_.driver_info += " | EGL " + std::string(headless_egl_.egl_version_string());
        }
    }
    gl::GLint max_tex = 4096;
    gl_.get_integerv(gl::kGlMaxTextureSize, &max_tex);
    caps_.max_texture_dim = static_cast<uint32_t>(std::max<gl::GLint>(1024, max_tex));
    caps_.hardware_accelerated = !is_software_gl_renderer(caps_.device_name);
    caps_.supports_compute = true;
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
        // Still release CPU-side tracked readback buffer even if context was lost
        if (readback_scratch_) {
            tracked_free(readback_scratch_, readback_scratch_bytes_, MemoryTag::Render);
            readback_scratch_ = nullptr;
            readback_scratch_bytes_ = 0u;
        }
        tracked_cpu_bytes_ = 0u;
        meshes_.clear();
        terrains_.clear();
        textures_.clear();
    }

    if (sdl_gl_ctx_ && config_.window) {
        config_.window->destroy_gl_context(sdl_gl_ctx_);
        sdl_gl_ctx_ = nullptr;
    }
    headless_egl_.shutdown();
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
    auto it = textures_.find(tex_asset_id);
    if (it == textures_.end()) return;
    if (make_context_current() && it->second != 0u) {
        gl_.delete_textures(1, &it->second);
    }
    textures_.erase(it);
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
    if (!initialized_ || textures_.empty()) return 0u;
    std::vector<uint64_t> dead;
    for (const auto& [id, _] : textures_) {
        if (assets.get_texture(id) == nullptr) {
            dead.push_back(id);
        }
    }
    if (dead.empty()) return 0u;
    const bool ctx_ok = make_context_current();
    for (uint64_t id : dead) {
        auto it = textures_.find(id);
        if (it == textures_.end()) continue;
        if (ctx_ok && it->second != 0u) {
            gl_.delete_textures(1, &it->second);
        }
        textures_.erase(it);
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

gl::GLuint GlRhiBackend::ensure_texture(uint64_t tex_id, const assets::AssetRegistry& assets) {
    if (tex_id == 0u) return default_white_tex_;
    if (auto it = textures_.find(tex_id); it != textures_.end()) {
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
    const gl::GLint internal_fmt = td->srgb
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

    textures_.emplace(tex_id, tex);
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

    const RhiSceneCameraAndLights sc = extract_rhi_scene_camera_and_lights(world, config_.ambient_color);
    const float aspect = static_cast<float>(w) / static_cast<float>(h);
    const Mat4 view = Mat4::look_at(sc.cam_pos, sc.cam_pos + sc.cam_fwd, sc.cam_up);
    const Mat4 proj = make_perspective_gl(radians(sc.fov_deg), aspect, sc.near_z, sc.far_z);
    const Mat4 view_proj = proj * view;

    const Vec3 sun_l = normalize(-sc.sun_dir);
    const Vec3 sun_up = (std::abs(sun_l.y) > 0.95f) ? Vec3(0.0f, 0.0f, 1.0f) : Vec3(0.0f, 1.0f, 0.0f);
    const float ext = std::min(config_.shadow_ortho_half_extent, 32.0f);
    const Vec3 focus(0.0f, 0.0f, 0.0f);
    const Mat4 light_view = Mat4::look_at(focus + sun_l * (ext * 1.4f), focus, sun_up);
    const Mat4 light_proj = make_ortho_gl(-ext, ext, -ext, ext, 0.5f, ext * 3.2f);
    const Mat4 light_vp = light_proj * light_view;

    struct GlDrawItem {
        const GlMesh* mesh = nullptr;
        Mat4 model{Mat4::identity()};
        Float4 base_color{1.0f, 1.0f, 1.0f, 1.0f};
        float metallic = 0.0f;
        float roughness = 0.5f;
        float emissive = 0.0f;
        uint8_t alpha_mode = 0u;
        float alpha_cutoff = 0.5f;
        bool cast_shadows = true;
        bool double_sided = false;
        bool has_albedo_tex = false;
        gl::GLuint albedo_tex = 0u;
        float dist_sq = 0.0f;
    };

    std::vector<GlDrawItem> opaque_draws;
    std::vector<GlDrawItem> blend_draws;
    uint32_t total_instances = 0u;

    world.each<ecs::TransformComponent, ecs::MeshRendererComponent>(
        [&](ecs::Entity e, const ecs::TransformComponent& tf, const ecs::MeshRendererComponent& mr) {
            if (!mr.visible) return;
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
            item.albedo_tex = default_white_tex_;
            if (const auto* mc = world.get<ecs::MaterialComponent>(e)) {
                item.base_color = mc->base_color;
                item.metallic = std::clamp(mc->metallic, 0.0f, 1.0f);
                item.roughness = std::clamp(mc->roughness, 0.045f, 1.0f);
                item.emissive = std::max(0.0f, mc->emissive);
                item.alpha_mode = mc->alpha_mode;
                item.alpha_cutoff = std::clamp(mc->alpha_cutoff, 0.0f, 1.0f);
                if (mc->albedo_tex_id != 0u) {
                    item.albedo_tex = ensure_texture(mc->albedo_tex_id, assets);
                    item.has_albedo_tex = (item.albedo_tex != default_white_tex_);
                }
            }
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
                    ? ensure_texture(layer.desc.albedo_tex_id, assets)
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
                    item.has_albedo_tex = has_tex;
                    item.dist_sq = d2;
                    opaque_draws.push_back(item);
                }
            }
        });

    std::sort(blend_draws.begin(), blend_draws.end(),
              [](const GlDrawItem& a, const GlDrawItem& b) { return a.dist_sq > b.dist_sq; });

    RhiFrameStats stats{};
    stats.total_instances = total_instances;
    stats.active_backend = RhiBackendKind::OpenGL;

    // 1. Directional Shadow Map Pass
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
    gl_.clear(gl::kGlDepthBufferBit);

    if (sc.sun_cast_shadows) {
        gl_.use_program(shadow_prog_);
        const gl::GLint loc_lmvp = gl_.get_uniform_location(shadow_prog_, "u_light_mvp");
        for (const GlDrawItem& item : opaque_draws) {
            if (!item.cast_shadows) continue;
            const Mat4 lmvp = light_vp * item.model;
            gl_.uniform_matrix4fv(loc_lmvp, 1, gl::kGlFalse, &lmvp.cols[0].x);
            gl_.bind_vertex_array(item.mesh->vao);
            gl_.draw_elements(gl::kGlTriangles, static_cast<gl::GLsizei>(item.mesh->index_count),
                              gl::kGlUnsignedInt, nullptr);
            ++stats.shadow_draws;
        }
    }
    gl_.disable(gl::kGlPolygonOffsetFill);

    // 2. HDR Scene Pass: Sky Gradient -> Terrain -> Opaque PBR -> Sorted Blend PBR
    gl_.bind_framebuffer(gl::kGlFramebuffer, hdr_fbo_);
    gl_.viewport(0, 0, static_cast<gl::GLsizei>(w), static_cast<gl::GLsizei>(h));
    gl_.clear_color(0.0f, 0.0f, 0.0f, 1.0f);
    gl_.clear_depth(1.0);
    gl_.clear(gl::kGlColorBufferBit | gl::kGlDepthBufferBit);

    // 2a. Sky gradient background
    gl_.disable(gl::kGlDepthTest);
    gl_.depth_mask(gl::kGlFalse);
    gl_.disable(gl::kGlCullFace);
    gl_.use_program(sky_prog_);
    const Float3 sky_zenith = sc.fog_density > 0.0f
        ? Float3{sc.fog_color.x * 0.12f, sc.fog_color.y * 0.16f, sc.fog_color.z * 0.24f}
        : Float3{0.04f, 0.06f, 0.10f};
    const Float3 sky_horizon = sc.fog_density > 0.0f
        ? Float3{sc.fog_color.x * 0.32f, sc.fog_color.y * 0.38f, sc.fog_color.z * 0.48f}
        : Float3{0.04f, 0.06f, 0.10f};
    gl_.uniform_3f(gl_.get_uniform_location(sky_prog_, "u_sky_zenith"),
                   sky_zenith.x, sky_zenith.y, sky_zenith.z);
    gl_.uniform_3f(gl_.get_uniform_location(sky_prog_, "u_sky_horizon"),
                   sky_horizon.x, sky_horizon.y, sky_horizon.z);
    gl_.bind_vertex_array(empty_vao_);
    gl_.draw_arrays(gl::kGlTriangles, 0, 3);

    gl_.enable(gl::kGlDepthTest);
    gl_.depth_mask(gl::kGlTrue);
    gl_.depth_func(gl::kGlLequal);
    gl_.enable(gl::kGlCullFace);
    gl_.cull_face(gl::kGlBack);
    gl_.front_face(gl::kGlCcw);

    gl_.active_texture(gl::kGlTexture0 + 1u);
    gl_.bind_texture(gl::kGlTexture2D, shadow_tex_);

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
            gl_.uniform_3f(gl_.get_uniform_location(terrain_prog_, "u_offset"),
                           tf.position.x, tf.position.y, tf.position.z);
            gl_.uniform_matrix4fv(gl_.get_uniform_location(terrain_prog_, "u_view_proj"), 1, gl::kGlFalse, &view_proj.cols[0].x);
            gl_.uniform_matrix4fv(gl_.get_uniform_location(terrain_prog_, "u_light_vp"), 1, gl::kGlFalse, &light_vp.cols[0].x);
            gl_.uniform_3f(gl_.get_uniform_location(terrain_prog_, "u_cam_pos"), sc.cam_pos.x, sc.cam_pos.y, sc.cam_pos.z);
            gl_.uniform_4f(gl_.get_uniform_location(terrain_prog_, "u_sun_dir_int"),
                           sc.sun_dir.x, sc.sun_dir.y, sc.sun_dir.z, sc.sun_intensity);
            gl_.uniform_4f(gl_.get_uniform_location(terrain_prog_, "u_sun_color_bias"),
                           sc.sun_color.x, sc.sun_color.y, sc.sun_color.z, config_.shadow_bias);
            gl_.uniform_3f(gl_.get_uniform_location(terrain_prog_, "u_ambient_color"),
                           sc.ambient_color.x, sc.ambient_color.y, sc.ambient_color.z);
            gl_.uniform_1i(gl_.get_uniform_location(terrain_prog_, "u_sun_cast_shadows"), sc.sun_cast_shadows ? 1 : 0);
            gl_.uniform_1f(gl_.get_uniform_location(terrain_prog_, "u_shadow_inv_res"), 1.0f / static_cast<float>(shadow_size_));
            gl_.uniform_4f(gl_.get_uniform_location(terrain_prog_, "u_fog_color_density"),
                           sc.fog_color.x, sc.fog_color.y, sc.fog_color.z, sc.fog_density);
            gl_.uniform_4f(gl_.get_uniform_location(terrain_prog_, "u_fog_params"),
                           sc.fog_height_falloff, sc.fog_start, 0.0f, 0.0f);
            gl_.uniform_1i(gl_.get_uniform_location(terrain_prog_, "u_debug_view_mode"),
                           static_cast<gl::GLint>(debug_view_mode_));
            gl_.uniform_1i(gl_.get_uniform_location(terrain_prog_, "u_shadow_map"), 1);

            gl_.bind_vertex_array(tm.vao);
            gl_.draw_elements(gl::kGlTriangles, static_cast<gl::GLsizei>(tm.index_count), gl::kGlUnsignedInt, nullptr);
            ++stats.visible_draws;
            stats.triangles_rendered += tm.index_count / 3u;
        });

    // 2c. PBR Scene Meshes (Opaque + Mask, then Blend)
    gl_.use_program(pbr_prog_);
    gl_.uniform_matrix4fv(gl_.get_uniform_location(pbr_prog_, "u_view_proj"), 1, gl::kGlFalse, &view_proj.cols[0].x);
    gl_.uniform_matrix4fv(gl_.get_uniform_location(pbr_prog_, "u_light_vp"), 1, gl::kGlFalse, &light_vp.cols[0].x);
    gl_.uniform_3f(gl_.get_uniform_location(pbr_prog_, "u_cam_pos"), sc.cam_pos.x, sc.cam_pos.y, sc.cam_pos.z);
    gl_.uniform_4f(gl_.get_uniform_location(pbr_prog_, "u_sun_dir_int"),
                   sc.sun_dir.x, sc.sun_dir.y, sc.sun_dir.z, sc.sun_intensity);
    gl_.uniform_4f(gl_.get_uniform_location(pbr_prog_, "u_sun_color_bias"),
                   sc.sun_color.x, sc.sun_color.y, sc.sun_color.z, config_.shadow_bias);
    gl_.uniform_3f(gl_.get_uniform_location(pbr_prog_, "u_ambient_color"),
                   sc.ambient_color.x, sc.ambient_color.y, sc.ambient_color.z);
    gl_.uniform_1i(gl_.get_uniform_location(pbr_prog_, "u_sun_cast_shadows"), sc.sun_cast_shadows ? 1 : 0);
    gl_.uniform_1f(gl_.get_uniform_location(pbr_prog_, "u_shadow_inv_res"), 1.0f / static_cast<float>(shadow_size_));
    gl_.uniform_4f(gl_.get_uniform_location(pbr_prog_, "u_fog_color_density"),
                   sc.fog_color.x, sc.fog_color.y, sc.fog_color.z, sc.fog_density);
    gl_.uniform_4f(gl_.get_uniform_location(pbr_prog_, "u_fog_params"),
                   sc.fog_height_falloff, sc.fog_start, 0.0f, 0.0f);
    gl_.uniform_1i(gl_.get_uniform_location(pbr_prog_, "u_debug_view_mode"),
                   static_cast<gl::GLint>(debug_view_mode_));
    gl_.uniform_1i(gl_.get_uniform_location(pbr_prog_, "u_albedo_tex"), 0);
    gl_.uniform_1i(gl_.get_uniform_location(pbr_prog_, "u_shadow_map"), 1);

    const int pt_count = static_cast<int>(std::min<size_t>(sc.point_lights.size(), 16u));
    gl_.uniform_1i(gl_.get_uniform_location(pbr_prog_, "u_point_count"), pt_count);
    for (int i = 0; i < pt_count; ++i) {
        const auto& pl = sc.point_lights[static_cast<size_t>(i)];
        const std::string p_name = std::format("u_point_pos_range[{}]", i);
        const std::string c_name = std::format("u_point_col_int[{}]", i);
        gl_.uniform_4f(gl_.get_uniform_location(pbr_prog_, p_name.c_str()),
                       pl.position.x, pl.position.y, pl.position.z, pl.range);
        gl_.uniform_4f(gl_.get_uniform_location(pbr_prog_, c_name.c_str()),
                       pl.color.x, pl.color.y, pl.color.z, pl.intensity);
    }

    const int sp_count = static_cast<int>(std::min<size_t>(sc.spot_lights.size(), 8u));
    gl_.uniform_1i(gl_.get_uniform_location(pbr_prog_, "u_spot_count"), sp_count);
    for (int i = 0; i < sp_count; ++i) {
        const auto& sl = sc.spot_lights[static_cast<size_t>(i)];
        const std::string p_name = std::format("u_spot_pos_range[{}]", i);
        const std::string d_name = std::format("u_spot_dir_inner[{}]", i);
        const std::string c_name = std::format("u_spot_col_outer[{}]", i);
        const std::string i_name = std::format("u_spot_int[{}]", i);
        gl_.uniform_4f(gl_.get_uniform_location(pbr_prog_, p_name.c_str()),
                       sl.position.x, sl.position.y, sl.position.z, sl.range);
        gl_.uniform_4f(gl_.get_uniform_location(pbr_prog_, d_name.c_str()),
                       sl.direction.x, sl.direction.y, sl.direction.z, sl.inner_cos);
        gl_.uniform_4f(gl_.get_uniform_location(pbr_prog_, c_name.c_str()),
                       sl.color.x, sl.color.y, sl.color.z, sl.outer_cos);
        gl_.uniform_1f(gl_.get_uniform_location(pbr_prog_, i_name.c_str()), sl.intensity);
    }

    const gl::GLint loc_model = gl_.get_uniform_location(pbr_prog_, "u_model");
    const gl::GLint loc_nmat = gl_.get_uniform_location(pbr_prog_, "u_normal_mat");
    const gl::GLint loc_base = gl_.get_uniform_location(pbr_prog_, "u_base_color");
    const gl::GLint loc_pbr = gl_.get_uniform_location(pbr_prog_, "u_pbr_params");
    const gl::GLint loc_amode = gl_.get_uniform_location(pbr_prog_, "u_alpha_mode");
    const gl::GLint loc_utex = gl_.get_uniform_location(pbr_prog_, "u_use_albedo_tex");

    auto submit_draw = [&](const GlDrawItem& item) {
        float nmat[9]{};
        compute_gl_normal_mat3_col_major(item.model, nmat);
        gl_.uniform_matrix4fv(loc_model, 1, gl::kGlFalse, &item.model.cols[0].x);
        gl_.uniform_matrix3fv(loc_nmat, 1, gl::kGlFalse, nmat);
        gl_.uniform_4f(loc_base, item.base_color.x, item.base_color.y, item.base_color.z, item.base_color.w);
        gl_.uniform_4f(loc_pbr, item.metallic, item.roughness, item.emissive, item.alpha_cutoff);
        gl_.uniform_1i(loc_amode, static_cast<gl::GLint>(item.alpha_mode));
        gl_.uniform_1i(loc_utex, item.has_albedo_tex ? 1 : 0);

        gl_.active_texture(gl::kGlTexture0);
        gl_.bind_texture(gl::kGlTexture2D, item.albedo_tex);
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

    // 3. ACES Filmic Tonemap + Linear->sRGB pass -> LDR RGBA8 FBO
    gl_.bind_framebuffer(gl::kGlFramebuffer, ldr_fbo_);
    gl_.viewport(0, 0, static_cast<gl::GLsizei>(w), static_cast<gl::GLsizei>(h));
    gl_.disable(gl::kGlDepthTest);
    gl_.disable(gl::kGlCullFace);
    gl_.use_program(tonemap_prog_);
    gl_.active_texture(gl::kGlTexture0);
    gl_.bind_texture(gl::kGlTexture2D, hdr_color_tex_);
    gl_.uniform_1i(gl_.get_uniform_location(tonemap_prog_, "u_hdr_tex"), 0);
    gl_.active_texture(gl::kGlTexture0 + 1u);
    gl_.bind_texture(gl::kGlTexture2D, hdr_depth_tex_);
    gl_.uniform_1i(gl_.get_uniform_location(tonemap_prog_, "u_depth_tex"), 1);
    const float eff_exposure = (cinematic_post_.active && cinematic_post_.exposure > 0.0f)
        ? cinematic_post_.exposure
        : config_.exposure;
    gl_.uniform_1f(gl_.get_uniform_location(tonemap_prog_, "u_exposure"), eff_exposure);
    gl_.uniform_1i(gl_.get_uniform_location(tonemap_prog_, "u_debug_view_mode"),
                   static_cast<gl::GLint>(debug_view_mode_));
    if (cinematic_post_.active) {
        gl_.uniform_4f(gl_.get_uniform_location(tonemap_prog_, "u_dof_params"),
                       cinematic_post_.dof_focus_dist, cinematic_post_.dof_aperture,
                       cinematic_post_.dof_focal_length, cinematic_post_.letterbox_aspect);
        gl_.uniform_4f(gl_.get_uniform_location(tonemap_prog_, "u_fade_rgba"),
                       cinematic_post_.fade_rgba.x, cinematic_post_.fade_rgba.y,
                       cinematic_post_.fade_rgba.z, cinematic_post_.fade_rgba.w);
    } else {
        gl_.uniform_4f(gl_.get_uniform_location(tonemap_prog_, "u_dof_params"), 10.0f, 0.0f, 50.0f, 0.0f);
        gl_.uniform_4f(gl_.get_uniform_location(tonemap_prog_, "u_fade_rgba"), 0.0f, 0.0f, 0.0f, 0.0f);
    }
    gl_.uniform_4f(gl_.get_uniform_location(tonemap_prog_, "u_cine_misc"),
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

        // Upload/cache R8 SDF font atlas texture when provided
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
        gl_.uniform_2f(gl_.get_uniform_location(ui_prog_, "u_inv_viewport"),
                       1.0f / static_cast<float>(w), 1.0f / static_cast<float>(h));
        gl_.uniform_1i(gl_.get_uniform_location(ui_prog_, "u_ui_tex"), 0);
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
                bind_tex = ensure_texture(cmd.texture_id, assets);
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
    stats.gpu_ms = stats.cpu_ms;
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

    // Flip OpenGL bottom-up rows to top-down matching Vulkan & Software PPM convention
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

RhiBackendInfo probe_opengl_backend() {
    RhiBackendInfo info{};
    info.kind = RhiBackendKind::OpenGL;
    info.name = "opengl";
    info.compiled_in = true;
    info.caps.backend = RhiBackendKind::OpenGL;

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
    GlDispatchTable g{};
    if (auto st = g.load(egl.get_proc_address, nullptr); !st) {
        ctx.shutdown();
        info.runtime_available = false;
        info.detail = st.error().message;
        return info;
    }

    info.runtime_available = true;
    info.caps.supports_compute = true;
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
    info.detail = std::format("EGL {} Surfaceless OpenGL 4.6 Core ready ({})",
                              ctx.egl_version_string(), info.caps.device_name);
    ctx.shutdown();
    return info;
}

} // namespace stratum::rhi
