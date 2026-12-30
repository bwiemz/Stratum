#version 460
#extension GL_EXT_nonuniform_qualifier : require

layout(location = 0) in vec3 in_world_pos;
layout(location = 1) in vec3 in_world_normal;
layout(location = 2) in vec3 in_world_tangent;
layout(location = 3) in vec2 in_uv;
layout(location = 4) flat in uint in_material_id;
layout(location = 5) in vec4 in_instance_tint;

layout(location = 0) out vec4 out_hdr_color;
layout(location = 1) out float out_reactive;
layout(location = 2) out float out_transparency;

const uint kMaxCascades = 4u;
const uint kMaxLocalShadowSlots = 16u;
const float PI = 3.14159265359;

struct GpuMaterialData {
    vec4 base_color;
    float metallic;
    float roughness;
    float emissive;
    uint flags;
    uint albedo_tex_idx;
    uint normal_tex_idx;
    uint orm_tex_idx;
    uint emissive_tex_idx;
    float clearcoat;
    float clearcoat_roughness;
    float sheen;
    float subsurface;
    vec4 sheen_color_cutoff;
    vec4 subsurface_color_mode;
};

struct GpuLightData {
    vec4 pos_range;
    vec4 dir_type;
    vec4 color_intensity;
    vec4 spot_area_params;
    vec4 area_right;
    vec4 area_up;
};

layout(std140, set = 0, binding = 0) uniform SceneUBO {
    mat4 view;
    mat4 proj;
    mat4 view_proj;
    mat4 light_view_proj;
    vec4 cam_frustum[6];
    vec4 light_frustum[6];
    vec4 camera_pos;
    vec4 sun_dir;
    vec4 sun_color;
    vec4 ambient_color;
    uint instance_count;
    uint width;
    uint height;
    uint shadow_res;
    mat4 inv_proj;
    mat4 inv_view_proj;
    mat4 prev_view_proj;
    mat4 jittered_view_proj;
    vec4 gi_origin;
    vec4 gi_extent;
    vec4 post_params;
    uint nextgen_flags;
    uint frame_index;
    float jitter_x;
    float jitter_y;
} ubo;

layout(std430, set = 0, binding = 3) readonly buffer MaterialBuffer {
    GpuMaterialData materials[];
};

layout(set = 0, binding = 4) uniform sampler2D shadow_map;
layout(set = 0, binding = 5) uniform sampler3D gi_probes;

layout(std140, set = 0, binding = 7) uniform LightingUBO {
    mat4 csm_view_proj[kMaxCascades];
    vec4 csm_splits;
    mat4 local_shadow_vp[kMaxLocalShadowSlots];
    vec4 local_shadow_uv[kMaxLocalShadowSlots];
    vec4 fog_params;
    vec4 fog_color;
    vec4 cluster_params;
    uint cluster_z;
    uint light_count;
    uint csm_enabled;
    uint ibl_enabled;
    uint local_shadow_count;
    uint csm_shadow_res;
    uint atlas_shadow_res;
    float tex_lod_bias;
} lgt;

layout(std430, set = 0, binding = 8) readonly buffer LightBuffer {
    GpuLightData lights[];
};

layout(std430, set = 0, binding = 9) readonly buffer ClusterHeaderBuffer {
    uvec4 cluster_headers[];
};

layout(std430, set = 0, binding = 10) readonly buffer ClusterIndexBuffer {
    uint cluster_indices[];
};

layout(set = 0, binding = 11) uniform sampler2DArray csm_shadow_map;
layout(set = 0, binding = 12) uniform sampler2D local_shadow_atlas;
layout(set = 0, binding = 13) uniform samplerCube ibl_irradiance;
layout(set = 0, binding = 14) uniform samplerCube ibl_prefilter;
layout(set = 0, binding = 15) uniform sampler2D ibl_brdf_lut;

layout(set = 1, binding = 0) uniform sampler2D bindless_textures[1024];

float distribution_ggx(vec3 N, vec3 H, float roughness) {
    float a = roughness * roughness;
    float a2 = a * a;
    float NdotH = max(dot(N, H), 0.0);
    float NdotH2 = NdotH * NdotH;
    float denom = (NdotH2 * (a2 - 1.0) + 1.0);
    return a2 / max(PI * denom * denom, 1e-5);
}

float geometry_schlick_ggx(float NdotV, float roughness) {
    float r = roughness + 1.0;
    float k = (r * r) / 8.0;
    return NdotV / max(NdotV * (1.0 - k) + k, 1e-5);
}

float geometry_smith(vec3 N, vec3 V, vec3 L, float roughness) {
    return geometry_schlick_ggx(max(dot(N, V), 0.0), roughness) *
           geometry_schlick_ggx(max(dot(N, L), 0.0), roughness);
}

vec3 fresnel_schlick(float cos_theta, vec3 F0) {
    return F0 + (1.0 - F0) * pow(clamp(1.0 - cos_theta, 0.0, 1.0), 5.0);
}

vec3 fresnel_schlick_roughness(float cos_theta, vec3 F0, float roughness) {
    return F0 + (max(vec3(1.0 - roughness), F0) - F0) * pow(clamp(1.0 - cos_theta, 0.0, 1.0), 5.0);
}

float smooth_dist_atten(float dist, float range) {
    if (range <= 1e-5 || dist >= range) return 0.0;
    float r = dist / range;
    float r2 = r * r;
    float w = max(1.0 - r2 * r2, 0.0);
    return (w * w) / (dist * dist + 1.0);
}

// Charlie sheen distribution (Estevez & Kulla 2017)
float distribution_charlie(float roughness, float NdotH) {
    float inv_r = 1.0 / max(roughness * roughness, 0.02);
    float sin2h = max(1.0 - NdotH * NdotH, 0.0078125);
    return (2.0 + inv_r) * pow(sin2h, inv_r * 0.5) / (2.0 * PI);
}

float visibility_ashikhmin(float NdotV, float NdotL) {
    return 1.0 / max(4.0 * (NdotL + NdotV - NdotL * NdotV), 0.001);
}

vec3 eval_transparent_brdf(vec3 N, vec3 V, vec3 L, vec3 radiance,
                           vec3 albedo, float metallic, float roughness,
                           float clearcoat, float clearcoat_roughness,
                           float sheen, vec3 sheen_color,
                           float subsurface, vec3 subsurface_color) {
    float NdotV = max(dot(N, V), 0.001);
    float NdotL = max(dot(N, L), 0.0);
    vec3 H_raw = V + L;
    float H_len_sq = dot(H_raw, H_raw);
    vec3 H = (H_len_sq > 1e-8) ? (H_raw * inversesqrt(H_len_sq)) : N;
    float NdotH = max(dot(N, H), 0.0);
    float VdotH = max(dot(V, H), 0.0);
    vec3 contrib = vec3(0.0);

    if (NdotL > 0.0) {
        vec3 F0 = mix(vec3(0.04), albedo, metallic);
        float NDF = distribution_ggx(N, H, roughness);
        float G = geometry_smith(N, V, L, roughness);
        vec3 F = fresnel_schlick(VdotH, F0);
        vec3 spec = (NDF * G * F) / max(4.0 * NdotV * NdotL, 0.001);
        vec3 kD = (vec3(1.0) - F) * (1.0 - metallic);
        vec3 base_diff = kD * albedo / PI;

        vec3 sheen_lobe = vec3(0.0);
        if (sheen > 0.001) {
            float Ds = distribution_charlie(max(roughness, 0.2), NdotH);
            float Vs = visibility_ashikhmin(NdotV, NdotL);
            sheen_lobe = sheen * sheen_color * Ds * Vs;
            base_diff *= (1.0 - 0.35 * sheen);
        }

        vec3 coat = vec3(0.0);
        float coat_atten = 1.0;
        if (clearcoat > 0.001) {
            float cr = clamp(clearcoat_roughness, 0.04, 1.0);
            float Fc = 0.04 + 0.96 * pow(clamp(1.0 - VdotH, 0.0, 1.0), 5.0);
            coat = vec3(clearcoat * distribution_ggx(N, H, cr) * geometry_smith(N, V, L, cr) * Fc / max(4.0 * NdotV * NdotL, 0.001));
            coat_atten = 1.0 - clearcoat * Fc;
        }
        contrib += ((base_diff + spec + sheen_lobe) * coat_atten + coat) * radiance * NdotL;
    }
    if (subsurface > 0.001) {
        float wrap = max((dot(N, L) + 0.5) / 1.5, 0.0);
        vec3 back_dir = normalize(L + N * 0.45);
        float back_trans = pow(clamp(dot(V, -back_dir), 0.0, 1.0), 3.0);
        contrib += subsurface * subsurface_color * albedo * ((wrap * 0.45 + back_trans * 0.75) / PI) * radiance * (1.0 - metallic);
    }
    return contrib;
}

float sample_csm_shadow(vec3 world_pos, float linear_depth, vec3 N, vec3 L) {
    if (lgt.csm_enabled != 1u) {
        return 1.0;
    }
    uint cascade = 3u;
    if (linear_depth <= lgt.csm_splits.x) cascade = 0u;
    else if (linear_depth <= lgt.csm_splits.y) cascade = 1u;
    else if (linear_depth <= lgt.csm_splits.z) cascade = 2u;

    vec4 light_clip = lgt.csm_view_proj[cascade] * vec4(world_pos, 1.0);
    if (light_clip.w <= 0.0) return 1.0;
    vec3 proj_coords = light_clip.xyz / light_clip.w;
    vec2 uv = proj_coords.xy * 0.5 + 0.5;
    float current_depth = proj_coords.z;
    if (uv.x < 0.0 || uv.x > 1.0 || uv.y < 0.0 || uv.y > 1.0 || current_depth < 0.0 || current_depth > 1.0) {
        return 1.0;
    }
    float base_bias = ubo.sun_color.w * (1.0 + float(cascade) * 0.45);
    float bias = max(base_bias * (1.0 - max(dot(N, L), 0.0)), base_bias * 0.25);
    float d = texture(csm_shadow_map, vec3(uv, float(cascade))).r;
    return (current_depth - bias <= d) ? 1.0 : 0.0;
}

float sample_local_atlas_shadow(uint slot, vec3 world_pos, vec3 N, vec3 L, float base_bias) {
    if (slot >= kMaxLocalShadowSlots || slot >= lgt.local_shadow_count) {
        return 1.0;
    }
    vec4 clip = lgt.local_shadow_vp[slot] * vec4(world_pos, 1.0);
    if (clip.w <= 0.0) return 1.0;
    vec3 ndc = clip.xyz / clip.w;
    vec2 uv = ndc.xy * 0.5 + 0.5;
    float depth = ndc.z;
    if (uv.x < 0.0 || uv.x > 1.0 || uv.y < 0.0 || uv.y > 1.0 || depth < 0.0 || depth > 1.0) {
        return 1.0;
    }
    vec4 rect = lgt.local_shadow_uv[slot];
    vec2 texel = vec2(1.0 / float(max(lgt.atlas_shadow_res, 1u)));
    vec2 atlas_uv = clamp(rect.xy + uv * rect.zw, rect.xy + texel, rect.xy + rect.zw - texel);
    float bias = max(base_bias * (1.0 - max(dot(N, L), 0.0)), base_bias * 0.25);
    float d = texture(local_shadow_atlas, atlas_uv).r;
    return (depth - bias <= d) ? 1.0 : 0.0;
}

uint select_point_shadow_face(vec3 light_to_frag) {
    vec3 a = abs(light_to_frag);
    if (a.x >= a.y && a.x >= a.z) return light_to_frag.x >= 0.0 ? 0u : 1u;
    if (a.y >= a.x && a.y >= a.z) return light_to_frag.y >= 0.0 ? 2u : 3u;
    return light_to_frag.z >= 0.0 ? 4u : 5u;
}

float eval_height_fog(vec3 cam_pos, vec3 world_pos) {
    float density = lgt.fog_params.x;
    if (density <= 0.0) return 0.0;
    vec3 delta = world_pos - cam_pos;
    float dist = length(delta);
    float start_d = max(lgt.fog_params.z, 0.0);
    if (dist <= start_d || dist <= 1e-5) return 0.0;
    float eff_dist = dist - start_d;
    float falloff = max(lgt.fog_params.y, 0.0);
    float ray_y = delta.y / dist;
    float start_y = cam_pos.y + ray_y * start_d;
    float optical_depth = (falloff <= 1e-5)
        ? (density * eff_dist)
        : (density * exp(-clamp(falloff * start_y, -40.0, 40.0)) * eff_dist *
           ((abs(falloff * ray_y * eff_dist) < 1e-4)
                ? 1.0
                : ((1.0 - exp(-clamp(falloff * ray_y * eff_dist, -40.0, 40.0))) / (falloff * ray_y * eff_dist))));
    return clamp(1.0 - exp(-max(optical_depth, 0.0)), 0.0, clamp(lgt.fog_color.w, 0.0, 1.0));
}

void main() {
    GpuMaterialData mat = materials[in_material_id];
    vec4 albedo_sample = vec4(1.0);
    vec3 orm_tex = vec3(1.0, 1.0, 0.0);
    vec3 emissive_tex = vec3(0.0);
    if ((ubo.nextgen_flags & 1u) != 0u) {
        albedo_sample = texture(bindless_textures[nonuniformEXT(mat.albedo_tex_idx)], in_uv, lgt.tex_lod_bias);
        orm_tex = texture(bindless_textures[nonuniformEXT(mat.orm_tex_idx)], in_uv, lgt.tex_lod_bias).rgb;
        emissive_tex = texture(bindless_textures[nonuniformEXT(mat.emissive_tex_idx)], in_uv, lgt.tex_lod_bias).rgb;
    }

    float alpha = clamp(mat.base_color.a * in_instance_tint.a * albedo_sample.a, 0.0, 1.0);
    vec3 albedo = mat.base_color.rgb * in_instance_tint.rgb * albedo_sample.rgb;
    float roughness = clamp(mat.roughness * orm_tex.g, 0.045, 1.0);
    float metallic = clamp(mat.metallic, 0.0, 1.0);

    vec3 N = normalize(in_world_normal);
    if (!gl_FrontFacing) N = -N;
    vec3 V = normalize(ubo.camera_pos.xyz - in_world_pos);
    vec3 R = reflect(-V, N);

    vec3 view_pos = (ubo.view * vec4(in_world_pos, 1.0)).xyz;
    float linear_depth = max(-view_pos.z, lgt.cluster_params.x);

    vec3 L_sun = normalize(-ubo.sun_dir.xyz);

    uint debug_mode = (ubo.nextgen_flags >> 24u) & 0xFFu;
    if (debug_mode != 0u) {
        vec3 dbg_col = vec3(0.0);
        float dbg_alpha = 1.0;
        if (debug_mode == 1u) {
            if ((ubo.nextgen_flags & (1u << 23u)) != 0u) {
                dbg_col = mix(vec3(0.18, 0.88, 1.0), vec3(0.95, 0.98, 1.0), 0.35 + 0.65 * max(N.y, 0.0));
            } else {
                vec3 g = abs(fract(in_world_pos * 2.0 - 0.5) - 0.5) / max(fwidth(in_world_pos * 2.0), vec3(1e-4));
                float line = 1.0 - clamp(min(min(g.x, g.y), g.z), 0.0, 1.0);
                dbg_col = mix(vec3(0.08, 0.11, 0.16), vec3(0.24, 0.92, 1.0), line);
            }
            dbg_alpha = max(alpha, 0.55);
        } else if (debug_mode == 2u) {
            dbg_col = N * 0.5 + 0.5;
        } else if (debug_mode == 3u) {
            dbg_col = vec3(roughness);
        } else if (debug_mode == 4u) {
            dbg_col = mix(vec3(0.06, 0.09, 0.16), vec3(1.0, 0.92, 0.58), metallic);
        } else if (debug_mode == 5u) {
            dbg_col = pow(clamp(albedo, vec3(0.0), vec3(1.0)), vec3(1.0 / 2.2));
        } else if (debug_mode == 6u) {
            float vz = max(-view_pos.z, 0.1);
            float d = clamp(1.0 - log2(vz / 0.1) / log2(200.0 / 0.1), 0.0, 1.0);
            dbg_col = vec3(d);
        } else if (debug_mode == 7u) {
            float vz = max(-view_pos.z, 0.0);
            vec4 splits = (lgt.csm_enabled != 0u) ? lgt.csm_splits : vec4(12.0, 32.0, 80.0, 200.0);
            vec3 casc_col = vec3(0.96, 0.84, 0.18);
            if (vz <= splits.x)      casc_col = vec3(0.95, 0.22, 0.18);
            else if (vz <= splits.y) casc_col = vec3(0.20, 0.88, 0.28);
            else if (vz <= splits.z) casc_col = vec3(0.22, 0.48, 0.98);
            float sh = sample_csm_shadow(in_world_pos, vz, N, L_sun);
            dbg_col = casc_col * (0.55 + 0.45 * max(dot(N, L_sun), 0.15) * (0.45 + 0.55 * sh));
        } else if (debug_mode == 8u) {
            dbg_col = vec3(0.125, 0.0, 0.0);
        } else if (debug_mode == 9u) {
            ivec3 cell = ivec3(floor(in_world_pos * 1.35));
            uint h = (uint(cell.x) * 73856093u) ^ (uint(cell.y) * 19349663u) ^
                     (uint(cell.z) * 83492791u) ^ (in_material_id * 2654435761u);
            h ^= h >> 16u;
            h *= 0x7feb352du;
            h ^= h >> 15u;
            float hue = fract(float(h & 0xFFFFu) * 0.61803398875);
            vec3 k = abs(fract(vec3(hue) + vec3(0.0, 2.0 / 3.0, 1.0 / 3.0)) * 6.0 - 3.0) - 1.0;
            vec3 ccol = clamp(k, 0.0, 1.0) * 0.85 + 0.15;
            dbg_col = ccol * (0.62 + 0.38 * max(dot(N, L_sun), 0.15));
        } else if (debug_mode == 10u) {
            float sp = max(ubo.gi_origin.w, 1.5);
            vec3 cell_f = abs(fract((in_world_pos - ubo.gi_origin.xyz) / sp + 0.5) - 0.5);
            float grid_line = 1.0 - smoothstep(0.02, 0.06, min(min(cell_f.x, cell_f.y), cell_f.z));
            float node_glow = 1.0 - smoothstep(0.08, 0.16, length(cell_f));
            float hemi = 0.5 * N.y + 0.5;
            vec3 irr = mix(ubo.ambient_color.rgb * 0.65, ubo.ambient_color.rgb * 1.9 + vec3(0.14, 0.22, 0.30), hemi);
            dbg_col = clamp(irr + vec3(0.12, 0.55, 0.68) * grid_line * 0.45 + vec3(0.35, 0.96, 0.88) * node_glow, 0.0, 1.0);
        } else if (debug_mode == 12u) {
            float tr_r = clamp(max(alpha * 0.85, (1.0 - roughness) * 0.35), 0.0, 1.0);
            dbg_col = mix(vec3(0.10, 0.78, 0.85), vec3(1.0, 0.22, 0.55), tr_r);
            dbg_alpha = max(alpha, 0.75);
        } else {
            float t = clamp(float((mat.flags >> 24u) & 0xFFu) / 255.0, 0.0, 1.0);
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
            dbg_col = heat * (0.82 + 0.18 * max(dot(N, L_sun), 0.15));
            dbg_alpha = max(alpha, 0.65);
        }
        out_hdr_color = vec4(dbg_col, dbg_alpha);
        out_reactive = clamp(max(alpha * 0.85, (1.0 - roughness) * 0.30 * alpha), 0.0, 1.0);
        out_transparency = clamp(alpha, 0.0, 1.0);
        return;
    }

    float sun_shadow = sample_csm_shadow(in_world_pos, linear_depth, N, L_sun);
    vec3 direct = eval_transparent_brdf(
        N, V, L_sun, ubo.sun_color.rgb * ubo.sun_dir.w * sun_shadow,
        albedo, metallic, roughness,
        mat.clearcoat, mat.clearcoat_roughness,
        mat.sheen, mat.sheen_color_cutoff.rgb,
        mat.subsurface, mat.subsurface_color_mode.rgb);

    if (lgt.light_count > 0u) {
        uint gx = uint(max(lgt.cluster_params.z, 1.0));
        uint gy = uint(max(lgt.cluster_params.w, 1.0));
        uint gz = max(lgt.cluster_z, 1u);
        uint cx = clamp(uint(gl_FragCoord.x / float(max(ubo.width, 1u)) * float(gx)), 0u, gx - 1u);
        uint cy = clamp(uint(gl_FragCoord.y / float(max(ubo.height, 1u)) * float(gy)), 0u, gy - 1u);
        float near_z = max(lgt.cluster_params.x, 0.01);
        float far_z = max(lgt.cluster_params.y, near_z + 0.1);
        float z_norm = log(clamp(linear_depth, near_z, far_z) / near_z) / max(log(far_z / near_z), 1e-5);
        uint cz = clamp(uint(floor(z_norm * float(gz))), 0u, gz - 1u);
        uvec4 hdr = cluster_headers[cx + cy * gx + cz * (gx * gy)];
        for (uint i = 0u; i < hdr.y; ++i) {
            GpuLightData ld = lights[cluster_indices[hdr.x + i]];
            uint ltype = uint(ld.dir_type.w + 0.5);
            vec3 light_col = ld.color_intensity.rgb * ld.color_intensity.w;
            int shadow_slot = int(floor(ld.area_right.w + 0.5));

            if (ltype == 0u) {
                vec3 to_l = ld.pos_range.xyz - in_world_pos;
                float dist = length(to_l);
                float atten = smooth_dist_atten(dist, ld.pos_range.w);
                if (atten > 1e-5) {
                    vec3 L = to_l / max(dist, 1e-5);
                    float vis = 1.0;
                    if (shadow_slot >= 0) {
                        uint face = select_point_shadow_face(in_world_pos - ld.pos_range.xyz);
                        vis = sample_local_atlas_shadow(uint(shadow_slot) + face, in_world_pos, N, L, ld.area_up.w);
                    }
                    direct += eval_transparent_brdf(
                        N, V, L, light_col * atten * vis,
                        albedo, metallic, roughness,
                        mat.clearcoat, mat.clearcoat_roughness,
                        mat.sheen, mat.sheen_color_cutoff.rgb,
                        mat.subsurface, mat.subsurface_color_mode.rgb);
                }
            } else if (ltype == 1u) {
                vec3 to_l = ld.pos_range.xyz - in_world_pos;
                float dist = length(to_l);
                float atten = smooth_dist_atten(dist, ld.pos_range.w);
                if (atten > 1e-5) {
                    vec3 L = to_l / max(dist, 1e-5);
                    float cd = dot(-L, normalize(ld.dir_type.xyz));
                    float cos_outer = ld.spot_area_params.y;
                    float cos_inner = max(ld.spot_area_params.x, cos_outer + 1e-4);
                    float cone_t = clamp((cd - cos_outer) / (cos_inner - cos_outer), 0.0, 1.0);
                    float cone = cone_t * cone_t * (3.0 - 2.0 * cone_t);
                    if (cone > 1e-5) {
                        float vis = 1.0;
                        if (shadow_slot >= 0) {
                            vis = sample_local_atlas_shadow(uint(shadow_slot), in_world_pos, N, L, ld.area_up.w);
                        }
                        direct += eval_transparent_brdf(
                            N, V, L, light_col * atten * cone * vis,
                            albedo, metallic, roughness,
                            mat.clearcoat, mat.clearcoat_roughness,
                            mat.sheen, mat.sheen_color_cutoff.rgb,
                            mat.subsurface, mat.subsurface_color_mode.rgb);
                    }
                }
            } else {
                vec3 ln = normalize(ld.dir_type.xyz);
                vec3 lr = normalize(ld.area_right.xyz);
                vec3 lu = normalize(ld.area_up.xyz);
                float hw = max(ld.spot_area_params.x * 0.5, 0.01);
                float hh = max(ld.spot_area_params.y * 0.5, 0.01);
                float denom = dot(R, ln);
                vec3 plane_pt = (abs(denom) > 1e-4 && (dot(ld.pos_range.xyz - in_world_pos, ln) / denom) > 0.0)
                    ? (in_world_pos + R * (dot(ld.pos_range.xyz - in_world_pos, ln) / denom))
                    : (in_world_pos - ln * dot(in_world_pos - ld.pos_range.xyz, ln));
                vec3 local_pt = plane_pt - ld.pos_range.xyz;
                vec3 rep_pt = ld.pos_range.xyz +
                              lr * clamp(dot(local_pt, lr), -hw, hw) +
                              lu * clamp(dot(local_pt, lu), -hh, hh);
                vec3 to_rep = rep_pt - in_world_pos;
                float dist = length(to_rep);
                vec3 L = to_rep / max(dist, 1e-5);
                float emit_facing = max(dot(ln, -L), 0.15);
                float area_scale = clamp(ld.spot_area_params.x * ld.spot_area_params.y * 0.35, 0.25, 4.0);
                float atten = smooth_dist_atten(dist, ld.pos_range.w) * emit_facing * area_scale;
                if (atten > 1e-5) {
                    direct += eval_transparent_brdf(
                        N, V, L, light_col * atten,
                        albedo, metallic, roughness,
                        mat.clearcoat, mat.clearcoat_roughness,
                        mat.sheen, mat.sheen_color_cutoff.rgb,
                        mat.subsurface, mat.subsurface_color_mode.rgb);
                }
            }
        }
    }

    vec3 ambient = vec3(0.0);
    if (lgt.ibl_enabled != 0u && lgt.fog_params.w > 0.0) {
        float NdotV = max(dot(N, V), 0.001);
        vec3 F0 = mix(vec3(0.04), albedo, metallic);
        vec3 F_ibl = fresnel_schlick_roughness(NdotV, F0, roughness);
        vec3 irr = texture(ibl_irradiance, N).rgb;
        vec3 pref = textureLod(ibl_prefilter, R, roughness * 4.0).rgb;
        vec2 brdf = texture(ibl_brdf_lut, vec2(NdotV, roughness)).rg;
        ambient = ((vec3(1.0) - F_ibl) * (1.0 - metallic) * irr * albedo + pref * (F_ibl * brdf.x + brdf.y)) * lgt.fog_params.w;
    } else {
        ambient = ubo.ambient_color.rgb * albedo;
    }

    vec3 emissive = (mat.emissive_tex_idx != 3u)
        ? (emissive_tex * max(mat.emissive, 1.0) + albedo * mat.emissive)
        : (albedo * mat.emissive);
    vec3 color = ambient + direct + emissive;
    float fog_f = eval_height_fog(ubo.camera_pos.xyz, in_world_pos);
    color = mix(color, lgt.fog_color.rgb, fog_f);

    out_hdr_color = vec4(color, alpha);
    float em_luma = dot(max(emissive, vec3(0.0)), vec3(0.2126, 0.7152, 0.0722));
    // Transparent & refractive/glass draws always emit real GPU reactive & transparency masks
    out_reactive = clamp(max(alpha * 0.88, max(em_luma * 0.55, (1.0 - roughness) * 0.35 * alpha)), 0.0, 1.0);
    out_transparency = clamp(max(alpha, em_luma * 0.35), 0.0, 1.0);
}
