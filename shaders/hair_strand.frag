#version 460

layout(location = 0) in vec3 in_world_pos;
layout(location = 1) in vec3 in_tangent;
layout(location = 2) in vec3 in_normal;
layout(location = 3) in vec2 in_t_side;
layout(location = 4) in float in_strand_seed;
layout(location = 5) flat in uint in_mat_idx;
layout(location = 6) in vec4 in_curr_clip;
layout(location = 7) in vec4 in_prev_clip;

layout(location = 0) out vec4 out_hdr_color;
layout(location = 1) out vec2 out_velocity;
layout(location = 2) out vec4 out_normal_roughness;
layout(location = 3) out float out_reactive;

const uint kMaxCascades = 4u;
const uint kMaxLocalShadowSlots = 16u;
const float PI = 3.14159265359;

struct GpuLightData {
    vec4 pos_range;
    vec4 dir_type;
    vec4 color_intensity;
    vec4 spot_area_params;
    vec4 area_right;
    vec4 area_up;
};

struct GpuHairMaterial {
    vec4 root_color_roughness;     // rgb = root_color, a = longitudinal roughness
    vec4 tip_color_az_roughness;   // rgb = tip_color, a = azimuthal roughness
    vec4 spec_params;              // x = shift_rad, y = R intensity, z = TRT intensity, w = TT intensity
    vec4 ao_params;                // x = root_ao, yzw = reserved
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

layout(std140, set = 0, binding = 16) uniform DdgiUBO {
    vec4 grid_origin_enabled;
    vec4 probe_spacing_intensity;
    vec4 voxel_min_bias;
    vec4 voxel_size_view_bias;
    vec4 params0;
    vec4 params1;
    vec4 ray_rotation_quat;
    uvec4 probe_counts;
    uvec4 voxel_dims;
    uvec4 atlas_dims;
    uvec4 flags_and_counts;
} ddgi;

layout(set = 0, binding = 17) uniform sampler2D ddgi_irradiance_atlas;
layout(set = 0, binding = 18) uniform sampler2D ddgi_visibility_atlas;
layout(set = 0, binding = 19) uniform sampler2D ddgi_probe_data;
layout(set = 0, binding = 24) uniform sampler2D rt_shadow_mask;

layout(std430, set = 1, binding = 1) readonly buffer HairMaterialBuffer {
    GpuHairMaterial hair_materials[];
};

// Marschner / Kajiya-Kay dual-lobe anisotropic hair BSDF (R + shifted TRT + backlit TT + multi-scatter)
float gaussian_lobe(float x, float sigma) {
    float s = max(sigma, 0.04);
    float inv_s = 1.0 / s;
    float norm = inv_s * 0.39894228;
    return norm * exp(-0.5 * x * x * inv_s * inv_s);
}

vec3 eval_marschner_hair(vec3 T, vec3 N, vec3 V, vec3 L, vec3 radiance,
                         vec3 base_color, GpuHairMaterial mat, float strand_seed) {
    float sin_ti = clamp(dot(T, L), -0.999, 0.999);
    float sin_to = clamp(dot(T, V), -0.999, 0.999);
    float theta_i = asin(sin_ti);
    float theta_o = asin(sin_to);
    float theta_h = 0.5 * (theta_i + theta_o);
    float theta_d = 0.5 * (theta_o - theta_i);
    float cos_td = max(cos(theta_d), 0.05);

    // Azimuthal projection perpendicular to hair strand tangent
    vec3 L_perp = L - T * sin_ti;
    vec3 V_perp = V - T * sin_to;
    float lp_len = length(L_perp);
    float vp_len = length(V_perp);
    float cos_phi = (lp_len > 1e-4 && vp_len > 1e-4)
        ? clamp(dot(L_perp, V_perp) / (lp_len * vp_len), -1.0, 1.0)
        : 1.0;

    float beta_m = clamp(mat.root_color_roughness.a, 0.08, 0.85);
    float beta_n = clamp(mat.tip_color_az_roughness.a, 0.08, 0.85);
    float alpha = mat.spec_params.x + (strand_seed - 0.5) * 0.03;

    // Hair cuticle Fresnel (IOR ~ 1.55 -> F0 ~ 0.0465)
    float fresnel = 0.0465 + (1.0 - 0.0465) * pow(1.0 - cos_td, 5.0);

    // 1. Primary Specular Lobe (R): uncolored cuticle reflection shifted by -alpha
    float M_R = gaussian_lobe(theta_h - alpha, beta_m * 0.55);
    float N_R = 0.25 * sqrt(max(0.5 * (1.0 + cos_phi), 0.0));
    vec3 S_R = vec3(M_R * N_R * fresnel * mat.spec_params.y);

    // 2. Secondary Specular Lobe (TRT): pigment-tinted shifted specular + azimuthal glint
    float M_TRT = gaussian_lobe(theta_h + 1.5 * alpha, beta_m * 1.15);
    float glint = exp(-2.5 * (1.0 - max(cos_phi, 0.0)) / max(beta_n, 0.1));
    float N_TRT = 0.22 + 0.78 * glint;
    vec3 A_TRT = pow(max(base_color, vec3(0.01)), vec3(0.85)) * (1.0 - fresnel) * (1.0 - fresnel);
    vec3 S_TRT = A_TRT * (M_TRT * N_TRT * mat.spec_params.z);

    // 3. Forward-Scattering Transmission Lobe (TT): glowing backlit halo when cos_phi < 0
    float M_TT = gaussian_lobe(theta_h + 0.5 * alpha, beta_m * 0.65);
    float back_az = exp(-4.0 * max(1.0 + cos_phi, 0.0) / max(beta_n * 1.4, 0.15));
    vec3 A_TT = sqrt(max(base_color, vec3(0.01)));
    vec3 S_TT = A_TT * (M_TT * back_az * (1.0 - fresnel) * mat.spec_params.w);

    // 4. Kajiya-Kay diffuse + multi-scattering hair body illumination
    float sin_tl = sqrt(max(1.0 - sin_ti * sin_ti, 0.0));
    float wrap_nl = clamp((dot(N, L) + 0.55) / 1.55, 0.0, 1.0);
    vec3 diff = (base_color / PI) * mix(sin_tl, wrap_nl, 0.45);

    float inv_cos2 = min(1.0 / max(cos_td * cos_td, 0.18), 3.5);
    return (diff + (S_R + S_TRT + S_TT) * inv_cos2 * 0.55) * radiance;
}

vec2 ddgi_sign_not_zero(vec2 v) {
    return vec2(v.x >= 0.0 ? 1.0 : -1.0, v.y >= 0.0 ? 1.0 : -1.0);
}

vec2 ddgi_oct_encode(vec3 v) {
    float l1 = abs(v.x) + abs(v.y) + abs(v.z);
    vec2 p = v.xy * (1.0 / max(l1, 1e-8));
    if (v.z < 0.0) p = (1.0 - abs(p.yx)) * ddgi_sign_not_zero(p);
    return clamp(p, vec2(-1.0), vec2(1.0));
}

vec2 ddgi_probe_oct_uv(uvec3 pcoord, vec3 dir, uint interior_res, vec2 inv_atlas_dims) {
    uint tile = interior_res + 2u;
    uint tx = pcoord.x + pcoord.y * ddgi.probe_counts.x;
    uint ty = pcoord.z;
    vec2 oct01 = ddgi_oct_encode(dir) * 0.5 + 0.5;
    vec2 px = vec2(float(tx * tile), float(ty * tile)) + vec2(1.0) + oct01 * float(interior_res);
    return px * inv_atlas_dims;
}

vec4 sample_ddgi_irradiance(vec3 world_pos, vec3 N, vec3 V) {
    vec3 vmin = ddgi.voxel_min_bias.xyz;
    vec3 vmax = vmin + ddgi.voxel_size_view_bias.xyz;
    vec3 dist_out = max(vmin - world_pos, world_pos - vmax);
    vec3 fade_v = clamp(1.0 - max(dist_out, vec3(0.0)) / max(ddgi.probe_spacing_intensity.xyz, vec3(0.5)), vec3(0.0), vec3(1.0));
    float vol_w = fade_v.x * fade_v.y * fade_v.z;
    if (vol_w <= 1e-4) return vec4(0.0);

    vec3 spacing = max(ddgi.probe_spacing_intensity.xyz, vec3(1e-3));
    vec3 biased_pos = world_pos + N * ddgi.voxel_min_bias.w + V * ddgi.voxel_size_view_bias.w;
    vec3 grid_f = (biased_pos - ddgi.grid_origin_enabled.xyz) / spacing;
    ivec3 max_base = max(ivec3(ddgi.probe_counts.xyz) - ivec3(2), ivec3(0));
    ivec3 base_grid = clamp(ivec3(floor(grid_f)), ivec3(0), max_base);
    vec3 alpha = clamp(grid_f - vec3(base_grid), vec3(0.0), vec3(1.0));

    vec2 inv_irr = 1.0 / max(vec2(ddgi.atlas_dims.xy), vec2(1.0));
    vec3 sum_irrad = vec3(0.0);
    float sum_w = 0.0;
    for (uint i = 0u; i < 8u; ++i) {
        ivec3 offset_g = ivec3(int(i & 1u), int((i >> 1u) & 1u), int((i >> 2u) & 1u));
        uvec3 pcoord = uvec3(clamp(base_grid + offset_g, ivec3(0), ivec3(ddgi.probe_counts.xyz) - ivec3(1)));
        vec4 pdata = texelFetch(ddgi_probe_data, ivec2(int(pcoord.x + pcoord.y * ddgi.probe_counts.x), int(pcoord.z)), 0);
        if (pdata.w < 0.5) continue;
        vec3 trilin = mix(vec3(1.0) - alpha, alpha, vec3(offset_g));
        float weight = max(trilin.x * trilin.y * trilin.z, 1e-4);
        vec2 irr_uv = ddgi_probe_oct_uv(pcoord, N, 8u, inv_irr);
        vec3 enc = texture(ddgi_irradiance_atlas, irr_uv).rgb;
        sum_irrad += (enc * enc) * weight;
        sum_w += weight;
    }
    vec3 out_irrad = (sum_w > 1e-6) ? ((sum_irrad / sum_w) * ddgi.probe_spacing_intensity.w) : vec3(0.0);
    return vec4(out_irrad, vol_w);
}

float sample_shadow_pcf4_single(vec3 world_pos, vec3 N, vec3 L) {
    vec4 light_clip = ubo.light_view_proj * vec4(world_pos, 1.0);
    if (light_clip.w <= 0.0) return 1.0;
    vec3 proj_coords = light_clip.xyz / light_clip.w;
    vec2 uv = proj_coords.xy * 0.5 + 0.5;
    float current_depth = proj_coords.z;
    if (uv.x < 0.0 || uv.x > 1.0 || uv.y < 0.0 || uv.y > 1.0 || current_depth < 0.0 || current_depth > 1.0) return 1.0;
    float base_bias = ubo.sun_color.w;
    float bias = max(base_bias * (1.0 - max(dot(N, L), 0.0)), base_bias * 0.35);
    vec2 texel = vec2(1.0 / float(max(ubo.shadow_res, 1u)));
    const vec2 offsets[4] = vec2[4](vec2(-0.5, -0.5), vec2(0.5, -0.5), vec2(-0.5, 0.5), vec2(0.5, 0.5));
    float vis = 0.0;
    for (int i = 0; i < 4; ++i) {
        float d = texture(shadow_map, uv + offsets[i] * texel).r;
        vis += (current_depth - bias <= d) ? 1.0 : 0.0;
    }
    return vis * 0.25;
}

float sample_csm_shadow(vec3 world_pos, float linear_depth, vec3 N, vec3 L) {
    if (lgt.csm_enabled == 2u) return 1.0;
    if (lgt.csm_enabled == 0u) return sample_shadow_pcf4_single(world_pos, N, L);
    uint cascade = 3u;
    if (linear_depth <= lgt.csm_splits.x) cascade = 0u;
    else if (linear_depth <= lgt.csm_splits.y) cascade = 1u;
    else if (linear_depth <= lgt.csm_splits.z) cascade = 2u;

    vec4 light_clip = lgt.csm_view_proj[cascade] * vec4(world_pos, 1.0);
    if (light_clip.w <= 0.0) return 1.0;
    vec3 proj_coords = light_clip.xyz / light_clip.w;
    vec2 uv = proj_coords.xy * 0.5 + 0.5;
    float current_depth = proj_coords.z;
    if (uv.x < 0.0 || uv.x > 1.0 || uv.y < 0.0 || uv.y > 1.0 || current_depth < 0.0 || current_depth > 1.0) return 1.0;
    float base_bias = ubo.sun_color.w * (1.0 + float(cascade) * 0.45);
    float bias = max(base_bias * (1.0 - max(dot(N, L), 0.0)), base_bias * 0.35);
    vec2 texel = vec2(1.0 / float(max(lgt.csm_shadow_res, 1u)));
    const vec2 offsets[4] = vec2[4](vec2(-0.5, -0.5), vec2(0.5, -0.5), vec2(-0.5, 0.5), vec2(0.5, 0.5));
    float vis = 0.0;
    for (int i = 0; i < 4; ++i) {
        float d = texture(csm_shadow_map, vec3(uv + offsets[i] * texel, float(cascade))).r;
        vis += (current_depth - bias <= d) ? 1.0 : 0.0;
    }
    return vis * 0.25;
}

float smooth_dist_atten(float dist, float range) {
    if (range <= 1e-5 || dist >= range) return 0.0;
    float r = dist / range;
    float r2 = r * r;
    float w = max(1.0 - r2 * r2, 0.0);
    return (w * w) / (dist * dist + 1.0);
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
    float optical_depth = 0.0;
    if (falloff <= 1e-5) {
        optical_depth = density * eff_dist;
    } else {
        float exp_start = exp(-clamp(falloff * start_y, -40.0, 40.0));
        float dy_scaled = falloff * (ray_y * eff_dist);
        if (abs(dy_scaled) < 1e-4) {
            optical_depth = density * exp_start * eff_dist;
        } else {
            float factor = (1.0 - exp(-clamp(dy_scaled, -40.0, 40.0))) / dy_scaled;
            optical_depth = density * exp_start * eff_dist * factor;
        }
    }
    return clamp(1.0 - exp(-max(optical_depth, 0.0)), 0.0, clamp(lgt.fog_color.w, 0.0, 1.0));
}

void main() {
    GpuHairMaterial mat = hair_materials[in_mat_idx];
    float t_strand = clamp(in_t_side.x, 0.0, 1.0);
    float side_abs = abs(in_t_side.y);

    // Subtle melanin/per-strand tint variation + root-to-tip gradient + root-to-tip AO
    float melanin_var = 0.84 + 0.32 * in_strand_seed;
    float root_ao = mix(clamp(mat.ao_params.x, 0.05, 1.0), 1.0, smoothstep(0.0, 0.45, t_strand));
    float cyl_edge_ao = mix(1.0, 0.82, side_abs * side_abs);
    vec3 base_color = mix(mat.root_color_roughness.rgb, mat.tip_color_az_roughness.rgb, pow(t_strand, 0.7)) *
                      melanin_var * root_ao * cyl_edge_ao;

    vec3 T = normalize(in_tangent);
    vec3 N = normalize(in_normal);
    vec3 V = normalize(ubo.camera_pos.xyz - in_world_pos);
    vec3 view_pos = (ubo.view * vec4(in_world_pos, 1.0)).xyz;
    float linear_depth = max(-view_pos.z, lgt.cluster_params.x);

    // 1. Directional Sun + Shadows
    vec3 L_sun = normalize(-ubo.sun_dir.xyz);
    vec2 screen_uv = gl_FragCoord.xy / max(vec2(float(ubo.width), float(ubo.height)), vec2(1.0));
    float sun_shadow = ((ubo.nextgen_flags & 256u) != 0u)
        ? textureLod(rt_shadow_mask, screen_uv, 0.0).r
        : sample_csm_shadow(in_world_pos, linear_depth, N, L_sun);
    vec3 sun_rad = ubo.sun_color.rgb * ubo.sun_dir.w * mix(0.35, 1.0, sun_shadow);
    vec3 direct = eval_marschner_hair(T, N, V, L_sun, sun_rad, base_color, mat, in_strand_seed);

    // 2. Clustered Local Lights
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
        uint cidx = cx + cy * gx + cz * (gx * gy);
        uvec4 hdr = cluster_headers[cidx];

        for (uint i = 0u; i < hdr.y; ++i) {
            uint li = cluster_indices[hdr.x + i];
            GpuLightData ld = lights[li];
            uint ltype = uint(ld.dir_type.w + 0.5);
            vec3 light_col = ld.color_intensity.rgb * ld.color_intensity.w;
            vec3 to_l = ld.pos_range.xyz - in_world_pos;
            float dist = length(to_l);
            float atten = smooth_dist_atten(dist, ld.pos_range.w);
            if (atten <= 1e-5) continue;
            vec3 L = to_l / max(dist, 1e-5);
            if (ltype == 1u) {
                float cd = dot(-L, normalize(ld.dir_type.xyz));
                float cos_outer = ld.spot_area_params.y;
                float cos_inner = max(ld.spot_area_params.x, cos_outer + 1e-4);
                float ct = clamp((cd - cos_outer) / (cos_inner - cos_outer), 0.0, 1.0);
                atten *= ct * ct * (3.0 - 2.0 * ct);
            }
            if (atten > 1e-5) {
                direct += eval_marschner_hair(T, N, V, L, light_col * atten, base_color, mat, in_strand_seed);
            }
        }
    }

    // 3. Ambient / Split-Sum IBL + Optional DDGI
    vec3 ambient = vec3(0.0);
    if (lgt.ibl_enabled != 0u && lgt.fog_params.w > 0.0) {
        vec3 irradiance = texture(ibl_irradiance, N).rgb * lgt.fog_params.w;
        if (ddgi.flags_and_counts.x != 0u) {
            vec4 ddgi_s = sample_ddgi_irradiance(in_world_pos, N, V);
            irradiance = mix(irradiance, ddgi_s.rgb, ddgi_s.a);
        }
        vec3 R = reflect(-V, N);
        vec3 prefiltered = textureLod(ibl_prefilter, R, mat.root_color_roughness.a * 3.5).rgb * lgt.fog_params.w;
        ambient = irradiance * base_color * 0.72 + prefiltered * mix(vec3(0.06), base_color * 0.35, 0.5);
    } else {
        float hemi = 0.5 * N.y + 0.5;
        vec3 amb_l = mix(ubo.ambient_color.rgb * 0.55, ubo.ambient_color.rgb * 1.45, hemi);
        if (ddgi.flags_and_counts.x != 0u) {
            vec4 ddgi_s = sample_ddgi_irradiance(in_world_pos, N, V);
            amb_l = mix(amb_l, ddgi_s.rgb, ddgi_s.a);
        }
        ambient = amb_l * base_color;
    }

    vec3 color = max(ambient + direct, vec3(0.0));
    float fog_f = eval_height_fog(ubo.camera_pos.xyz, in_world_pos);
    color = mix(color, lgt.fog_color.rgb, fog_f);

    out_hdr_color = vec4(color, 1.0);
    //HAIR_NEXTGEN_OUTPUTS_BEGIN
    vec2 curr_ndc = in_curr_clip.xy / max(in_curr_clip.w, 1e-5);
    vec2 prev_ndc = in_prev_clip.xy / max(in_prev_clip.w, 1e-5);
    out_velocity = (curr_ndc - prev_ndc) * 0.5;
    out_normal_roughness = vec4(N * 0.5 + 0.5, clamp(mat.root_color_roughness.a, 0.05, 1.0));
    out_reactive = 0.65;
    //HAIR_NEXTGEN_OUTPUTS_END
}
