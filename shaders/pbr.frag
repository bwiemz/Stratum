#version 460

layout(location = 0) in vec3 in_world_pos;
layout(location = 1) in vec3 in_world_normal;
layout(location = 2) in vec2 in_uv;
layout(location = 3) flat in uint in_material_id;
layout(location = 4) in vec4 in_instance_tint;

layout(location = 0) out vec4 out_hdr_color;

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
    vec4 sheen_color_cutoff;    // xyz = sheen_color, w = alpha_cutoff
    vec4 subsurface_color_mode; // xyz = subsurface_color, w = float(alpha_mode)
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

const float PI = 3.14159265359;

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

float sample_shadow_pcf4(vec3 world_pos, vec3 N, vec3 L) {
    vec4 light_clip = ubo.light_view_proj * vec4(world_pos, 1.0);
    if (light_clip.w <= 0.0) {
        return 1.0;
    }
    vec3 proj_coords = light_clip.xyz / light_clip.w;
    vec2 uv = proj_coords.xy * 0.5 + 0.5;
    float current_depth = proj_coords.z;

    if (uv.x < 0.0 || uv.x > 1.0 || uv.y < 0.0 || uv.y > 1.0 || current_depth < 0.0 || current_depth > 1.0) {
        return 1.0;
    }

    float base_bias = ubo.sun_color.w;
    float bias = max(base_bias * (1.0 - max(dot(N, L), 0.0)), base_bias * 0.25);
    vec2 texel = vec2(1.0 / float(max(ubo.shadow_res, 1u)));

    const vec2 offsets[4] = vec2[4](
        vec2(-0.5, -0.5),
        vec2( 0.5, -0.5),
        vec2(-0.5,  0.5),
        vec2( 0.5,  0.5)
    );
    float vis = 0.0;
    for (int i = 0; i < 4; ++i) {
        float d = texture(shadow_map, uv + offsets[i] * texel).r;
        vis += (current_depth - bias <= d) ? 1.0 : 0.0;
    }
    return vis * 0.25;
}

vec3 debug_cluster_color(vec3 world_pos, uint salt) {
    ivec3 cell = ivec3(floor(world_pos * 1.35));
    uint h = (uint(cell.x) * 73856093u) ^ (uint(cell.y) * 19349663u) ^
             (uint(cell.z) * 83492791u) ^ (salt * 2654435761u);
    h ^= h >> 16u;
    h *= 0x7feb352du;
    h ^= h >> 15u;
    float hue = fract(float(h & 0xFFFFu) * 0.61803398875);
    vec3 k = abs(fract(vec3(hue) + vec3(0.0, 2.0 / 3.0, 1.0 / 3.0)) * 6.0 - 3.0) - 1.0;
    return clamp(k, 0.0, 1.0) * 0.85 + 0.15;
}

vec3 eval_debug_view(uint debug_mode,
                     vec3 world_pos,
                     vec3 N,
                     vec3 L,
                     vec3 albedo,
                     float roughness,
                     float metallic,
                     float shadow,
                     uint mat_flags) {
    if (debug_mode == 1u) {
        // Wireframe (hardware VK_POLYGON_MODE_LINE when bit 23 set; derivative grid fallback otherwise)
        if ((ubo.nextgen_flags & (1u << 23u)) != 0u) {
            return mix(vec3(0.18, 0.88, 1.0), vec3(0.95, 0.98, 1.0), 0.35 + 0.65 * max(N.y, 0.0));
        }
        vec3 g = abs(fract(world_pos * 2.0 - 0.5) - 0.5) / max(fwidth(world_pos * 2.0), vec3(1e-4));
        float line = 1.0 - clamp(min(min(g.x, g.y), g.z), 0.0, 1.0);
        return mix(vec3(0.08, 0.11, 0.16), vec3(0.24, 0.92, 1.0), line);
    }
    if (debug_mode == 2u) {
        return N * 0.5 + 0.5;
    }
    if (debug_mode == 3u) {
        return vec3(roughness);
    }
    if (debug_mode == 4u) {
        return mix(vec3(0.06, 0.09, 0.16), vec3(1.0, 0.92, 0.58), metallic);
    }
    if (debug_mode == 5u) {
        return pow(clamp(albedo, vec3(0.0), vec3(1.0)), vec3(1.0 / 2.2));
    }
    if (debug_mode == 6u) {
        float vz = max(-(ubo.view * vec4(world_pos, 1.0)).z, 0.1);
        float d = clamp(1.0 - log2(vz / 0.1) / log2(200.0 / 0.1), 0.0, 1.0);
        return vec3(d);
    }
    if (debug_mode == 7u) {
        float vz = max(-(ubo.view * vec4(world_pos, 1.0)).z, 0.0);
        vec3 casc_col = vec3(0.96, 0.84, 0.18);
        if (vz <= 12.0)      casc_col = vec3(0.95, 0.22, 0.18);
        else if (vz <= 32.0) casc_col = vec3(0.20, 0.88, 0.28);
        else if (vz <= 80.0) casc_col = vec3(0.22, 0.48, 0.98);
        float shade = 0.55 + 0.45 * max(dot(N, L), 0.15) * (0.45 + 0.55 * shadow);
        return casc_col * shade;
    }
    if (debug_mode == 8u) {
        return vec3(0.125, 0.0, 0.0);
    }
    if (debug_mode == 9u) {
        float shade = 0.62 + 0.38 * max(dot(N, L), 0.15);
        return debug_cluster_color(world_pos, in_material_id) * shade;
    }
    if (debug_mode == 10u) {
        // 10u: DDGI / GI Probe Lattice Visualization
        float sp = max(ubo.gi_origin.w, 1.5);
        vec3 pcoord = (world_pos - ubo.gi_origin.xyz) / sp;
        vec3 cell_f = abs(fract(pcoord + 0.5) - 0.5);
        float node_d = length(cell_f);
        float grid_line = 1.0 - smoothstep(0.02, 0.06, min(min(cell_f.x, cell_f.y), cell_f.z));
        float node_glow = 1.0 - smoothstep(0.08, 0.16, node_d);
        float hemi = 0.5 * N.y + 0.5;
        vec3 base_irrad = mix(ubo.ambient_color.rgb * 0.65, ubo.ambient_color.rgb * 1.9 + vec3(0.14, 0.22, 0.30), hemi);
        return clamp(base_irrad + vec3(0.12, 0.55, 0.68) * grid_line * 0.45 + vec3(0.35, 0.96, 0.88) * node_glow, 0.0, 1.0);
    }
    if (debug_mode == 12u) {
        float spec_w = (roughness < 0.22) ? (1.0 - roughness / 0.22) * 0.45 : 0.0;
        float r_val = clamp(max(spec_w, metallic * 0.35), 0.0, 1.0);
        vec3 c_lo = vec3(0.05, 0.12, 0.30);
        vec3 c_mid = vec3(0.10, 0.78, 0.85);
        vec3 c_hi = vec3(0.98, 0.30, 0.10);
        vec3 h = (r_val < 0.45) ? mix(c_lo, c_mid, r_val / 0.45) : mix(c_mid, c_hi, (r_val - 0.45) / 0.55);
        return h * (0.78 + 0.22 * max(dot(N, L), 0.15));
    }
    // 11u: Shader Complexity Heatmap
    float t = clamp(float((mat_flags >> 24u) & 0xFFu) / 255.0, 0.0, 1.0);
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
    return heat * (0.82 + 0.18 * max(dot(N, L), 0.15));
}

void main() {
    GpuMaterialData mat = materials[in_material_id];
    uint alpha_mode = uint(mat.subsurface_color_mode.w + 0.5);
    float alpha = mat.base_color.a * in_instance_tint.a;
    if (alpha_mode == 1u && alpha < mat.sheen_color_cutoff.w) {
        discard;
    }

    vec3 albedo = mat.base_color.rgb * in_instance_tint.rgb;
    float metallic = clamp(mat.metallic, 0.0, 1.0);
    float roughness = clamp(mat.roughness, 0.045, 1.0);

    vec3 N = normalize(in_world_normal);
    vec3 L = normalize(-ubo.sun_dir.xyz);

    uint debug_mode = (ubo.nextgen_flags >> 24u) & 0xFFu;
    if (debug_mode != 0u) {
        float dbg_shadow = (debug_mode == 7u) ? sample_shadow_pcf4(in_world_pos, N, L) : 1.0;
        out_hdr_color = vec4(eval_debug_view(debug_mode, in_world_pos, N, L, albedo, roughness, metallic, dbg_shadow, mat.flags), 1.0);
        return;
    }

    vec3 V = normalize(ubo.camera_pos.xyz - in_world_pos);
    vec3 H = normalize(V + L);

    vec3 F0 = mix(vec3(0.04), albedo, metallic);
    float NDF = distribution_ggx(N, H, roughness);
    float G = geometry_smith(N, V, L, roughness);
    vec3 F = fresnel_schlick(max(dot(H, V), 0.0), F0);

    vec3 specular = (NDF * G * F) / max(4.0 * max(dot(N, V), 0.0) * max(dot(N, L), 0.0), 0.001);
    vec3 kD = (vec3(1.0) - F) * (1.0 - metallic);
    float NdotL = max(dot(N, L), 0.0);

    float shadow = sample_shadow_pcf4(in_world_pos, N, L);
    vec3 radiance = ubo.sun_color.rgb * ubo.sun_dir.w;
    vec3 direct = (kD * albedo / PI + specular) * radiance * NdotL * shadow;

    float hemi = 0.5 * N.y + 0.5;
    vec3 ground_col = ubo.ambient_color.rgb * 0.45;
    vec3 sky_col = ubo.ambient_color.rgb * 1.45;
    vec3 ambient_light = mix(ground_col, sky_col, hemi);
    vec3 ambient = ambient_light * albedo * (1.0 - metallic * 0.5);

    vec3 emissive = albedo * mat.emissive;
    vec3 color = ambient + direct + emissive;

    out_hdr_color = vec4(color, 1.0);
}
