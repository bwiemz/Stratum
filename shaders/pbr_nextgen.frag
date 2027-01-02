#version 460
#extension GL_EXT_nonuniform_qualifier : require

layout(location = 0) in vec3 in_world_pos;
layout(location = 1) in vec3 in_world_normal;
layout(location = 2) in vec3 in_world_tangent;
layout(location = 3) in vec2 in_uv;
layout(location = 4) flat in uint in_material_id;
layout(location = 5) in vec4 in_instance_tint;
layout(location = 6) in vec4 in_curr_clip;
layout(location = 7) in vec4 in_prev_clip;

layout(location = 0) out vec4 out_hdr_color;
layout(location = 1) out vec2 out_velocity;
layout(location = 2) out vec4 out_normal_roughness;
layout(location = 3) out float out_reactive;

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
    vec4 sheen_color_cutoff;    // xyz = sheen_color, w = alpha_cutoff
    vec4 subsurface_color_mode; // xyz = subsurface_color, w = float(alpha_mode)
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

// Rank 11 Clustered Forward+, CSM, Local Shadow Atlas & IBL bindings
layout(std140, set = 0, binding = 7) uniform LightingUBO {
    mat4 csm_view_proj[kMaxCascades];
    vec4 csm_splits;
    mat4 local_shadow_vp[kMaxLocalShadowSlots];
    vec4 local_shadow_uv[kMaxLocalShadowSlots];
    vec4 fog_params;      // x=density, y=height_falloff, z=start_dist, w=ibl_intensity
    vec4 fog_color;       // xyz=color, w=max_opacity
    vec4 cluster_params;  // x=near, y=far, z=grid_x, w=grid_y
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

// Rank 26 Geometry-Aware Dynamic Diffuse GI (Voxel-Card DDGI)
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

// Rank 28 Virtual Texturing (Feedback-Driven Sparse-Page VT)
struct GpuVtSlotInfo {
    vec4 dims_mips_scale; // x = virtual_width, y = virtual_height, z = mip_levels, w = uv_scale
    vec4 tiles_and_layer; // x = tiles_x_mip0, y = tiles_y_mip0, z = page_table_layer, w = wrap_mode
};

layout(std140, set = 0, binding = 20) uniform VtUBO {
    uvec4 enabled_fb_dims; // x = enabled, y = fb_w, z = fb_h, w = frame_index
    vec4 atlas_params;     // x = atlas_w, y = atlas_h, z = tile_size (128), w = gutter (4)
    vec4 terrain_vt_params;// x = terrain_vt_slot, y = terrain_uv_scale, z = terrain_blend, w = mip_bias
    GpuVtSlotInfo slots[16];
} vt;

layout(set = 0, binding = 21) uniform usampler2DArray vt_page_table;
layout(set = 0, binding = 22) uniform sampler2D vt_physical_atlas;
layout(set = 0, binding = 23, r32ui) uniform uimage2D vt_feedback_img;
// Rank 29 Hardware Ray-Traced Soft Shadow Mask (r = sun_vis, g = primary_local_vis)
layout(set = 0, binding = 24) uniform sampler2D rt_shadow_mask;

layout(set = 1, binding = 0) uniform sampler2D bindless_textures[1024];

vec4 sample_virtual_texture(uint vt_slot, vec2 uv) {
    uint slot_idx = vt_slot - 1u;
    if (vt.enabled_fb_dims.x == 0u || vt_slot == 0u || slot_idx >= 16u) {
        return vec4(1.0);
    }
    GpuVtSlotInfo info = vt.slots[slot_idx];
    vec2 vdims = info.dims_mips_scale.xy;
    uint mip_count = uint(info.dims_mips_scale.z + 0.5);
    if (mip_count == 0u || vdims.x < 1.0 || vdims.y < 1.0) {
        return vec4(1.0);
    }

    vec2 scaled_uv = uv * max(info.dims_mips_scale.w, 1e-4);
    vec2 dx_texels = dFdx(scaled_uv) * vdims;
    vec2 dy_texels = dFdy(scaled_uv) * vdims;
    float d2x = dot(dx_texels, dx_texels);
    float d2y = dot(dy_texels, dy_texels);
    float max_grad_sq = max(d2x, d2y);
    float min_grad_sq = min(d2x, d2y);
    // Area-preserving anisotropic-aware LOD (clamped 4:1 ratio) avoids over-blurring grazing floors
    float eff_grad_sq = sqrt(max(max_grad_sq, 1e-8) * max(min_grad_sq, max_grad_sq * 0.0625));
    float lod = 0.5 * log2(max(eff_grad_sq, 1e-6)) + vt.terrain_vt_params.w;
    uint desired_mip = uint(clamp(floor(max(lod, 0.0)), 0.0, float(mip_count - 1u)));

    uint wrap_mode = uint(info.tiles_and_layer.w + 0.5);
    vec2 wuv = (wrap_mode == 0u) ? fract(scaled_uv) : clamp(scaled_uv, vec2(0.0), vec2(0.999999));

    uint tiles_x0 = max(uint(info.tiles_and_layer.x + 0.5), 1u);
    uint tiles_y0 = max(uint(info.tiles_and_layer.y + 0.5), 1u);
    uint pt_layer = uint(info.tiles_and_layer.z + 0.5);

    uint des_tx_cnt = max(1u, tiles_x0 >> desired_mip);
    uint des_ty_cnt = max(1u, tiles_y0 >> desired_mip);
    uint des_tx = min(uint(wuv.x * float(des_tx_cnt)), des_tx_cnt - 1u);
    uint des_ty = min(uint(wuv.y * float(des_ty_cnt)), des_ty_cnt - 1u);

    // 1/16 rotating pixel cadence feedback write (4x4 block -> 1 texel in 1/4x1/4 feedback target)
    uint px = uint(gl_FragCoord.x);
    uint py = uint(gl_FragCoord.y);
    uint phase = vt.enabled_fb_dims.w & 15u;
    if ((px & 3u) == (phase & 3u) && (py & 3u) == ((phase >> 2u) & 3u)) {
        ivec2 fb_coord = ivec2(int(px >> 2u), int(py >> 2u));
        if (fb_coord.x < int(vt.enabled_fb_dims.y) && fb_coord.y < int(vt.enabled_fb_dims.z)) {
            uint packed_req = (1u << 31u) |
                              ((vt_slot & 0x1Fu) << 26u) |
                              ((desired_mip & 0xFu) << 22u) |
                              ((des_ty & 0x7FFu) << 11u) |
                              (des_tx & 0x7FFu);
            // Atomic because overlapping draws write the same texel without a barrier; any winner is fine
            imageAtomicExchange(vt_feedback_img, fb_coord, packed_req);
        }
    }

    // O(1) Page-Table indirection lookup -> always yields finest resident ancestor mip
    uvec2 pt_entry = texelFetch(vt_page_table, ivec3(int(des_tx), int(des_ty), int(pt_layer)), int(desired_mip)).rg;
    uint phys_x = pt_entry.x & 0xFFu;
    uint phys_y = (pt_entry.x >> 8u) & 0xFFu;
    uint res_mip = min(pt_entry.y, mip_count - 1u);

    uint res_tx_cnt = max(1u, tiles_x0 >> res_mip);
    uint res_ty_cnt = max(1u, tiles_y0 >> res_mip);
    uint mip_shift = (res_mip >= desired_mip) ? (res_mip - desired_mip) : 0u;
    uint res_tx = min(des_tx >> mip_shift, res_tx_cnt - 1u);
    uint res_ty = min(des_ty >> mip_shift, res_ty_cnt - 1u);
    vec2 tile_coord = wuv * vec2(float(res_tx_cnt), float(res_ty_cnt));
    vec2 frac_in_tile = clamp(tile_coord - vec2(float(res_tx), float(res_ty)), vec2(0.0), vec2(1.0));

    float tile_sz = vt.atlas_params.z;
    float gutter = vt.atlas_params.w;
    float phys_tile_sz = tile_sz + 2.0 * gutter;
    vec2 px_in_atlas = vec2(float(phys_x), float(phys_y)) * phys_tile_sz +
                       vec2(gutter) + frac_in_tile * tile_sz;
    vec2 atlas_uv = px_in_atlas / max(vt.atlas_params.xy, vec2(1.0));
    return textureLod(vt_physical_atlas, atlas_uv, 0.0);
}

vec2 ddgi_sign_not_zero(vec2 v) {
    return vec2(v.x >= 0.0 ? 1.0 : -1.0, v.y >= 0.0 ? 1.0 : -1.0);
}

vec2 ddgi_oct_encode(vec3 v) {
    float l1 = abs(v.x) + abs(v.y) + abs(v.z);
    vec2 p = v.xy * (1.0 / max(l1, 1e-8));
    if (v.z < 0.0) {
        p = (1.0 - abs(p.yx)) * ddgi_sign_not_zero(p);
    }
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
    if (vol_w <= 1e-4) {
        return vec4(0.0);
    }

    vec3 spacing = max(ddgi.probe_spacing_intensity.xyz, vec3(1e-3));
    vec3 biased_pos = world_pos + N * ddgi.voxel_min_bias.w + V * ddgi.voxel_size_view_bias.w;
    vec3 grid_f = (biased_pos - ddgi.grid_origin_enabled.xyz) / spacing;
    ivec3 max_base = max(ivec3(ddgi.probe_counts.xyz) - ivec3(2), ivec3(0));
    ivec3 base_grid = clamp(ivec3(floor(grid_f)), ivec3(0), max_base);
    vec3 alpha = clamp(grid_f - vec3(base_grid), vec3(0.0), vec3(1.0));

    vec2 inv_irr = 1.0 / max(vec2(ddgi.atlas_dims.xy), vec2(1.0));
    vec2 inv_vis = 1.0 / max(vec2(ddgi.atlas_dims.zw), vec2(1.0));

    vec3 sum_irrad = vec3(0.0);
    float sum_w = 0.0;

    for (uint i = 0u; i < 8u; ++i) {
        ivec3 offset_g = ivec3(int(i & 1u), int((i >> 1u) & 1u), int((i >> 2u) & 1u));
        uvec3 pcoord = uvec3(clamp(base_grid + offset_g, ivec3(0), ivec3(ddgi.probe_counts.xyz) - ivec3(1)));

        vec4 pdata = texelFetch(ddgi_probe_data, ivec2(int(pcoord.x + pcoord.y * ddgi.probe_counts.x), int(pcoord.z)), 0);
        if (pdata.w < 0.5) {
            continue;
        }

        vec3 probe_pos = ddgi.grid_origin_enabled.xyz + vec3(pcoord) * spacing + pdata.xyz;
        vec3 trilin = mix(vec3(1.0) - alpha, alpha, vec3(offset_g));
        float weight = max(trilin.x * trilin.y * trilin.z, 1e-4);

        vec3 to_probe_true = probe_pos - world_pos;
        float true_len = length(to_probe_true);
        vec3 true_dir = (true_len > 1e-5) ? (to_probe_true / true_len) : N;
        float bf = (dot(true_dir, N) + 1.0) * 0.5;
        weight *= (bf * bf) + 0.05;

        vec3 biased_to_probe = probe_pos - biased_pos;
        float dist = length(biased_to_probe);
        vec3 probe_to_biased = (dist > 1e-5) ? (-biased_to_probe / dist) : (-N);
        vec2 vis_uv = ddgi_probe_oct_uv(pcoord, probe_to_biased, 16u, inv_vis);
        vec2 moments = texture(ddgi_visibility_atlas, vis_uv).rg;
        float cheb = 1.0;
        if (dist > moments.x) {
            float variance = max(moments.y - moments.x * moments.x, 1e-4);
            float diff = dist - moments.x;
            float p = variance / (variance + diff * diff);
            cheb = max(p * p * p, 0.0);
        }
        weight *= max(cheb, 1e-4);

        const float kCrush = 0.2;
        if (weight < kCrush) {
            weight *= (weight * weight) / (kCrush * kCrush);
        }

        vec2 irr_uv = ddgi_probe_oct_uv(pcoord, N, 8u, inv_irr);
        vec3 enc = texture(ddgi_irradiance_atlas, irr_uv).rgb;
        vec3 irrad = enc * enc;

        sum_irrad += irrad * weight;
        sum_w += weight;
    }

    vec3 out_irrad = (sum_w > 1e-6) ? ((sum_irrad / sum_w) * ddgi.probe_spacing_intensity.w) : vec3(0.0);
    return vec4(out_irrad, vol_w);
}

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

// Charlie sheen distribution (Estevez & Kulla 2017)
float distribution_charlie(float roughness, float NdotH) {
    float inv_r = 1.0 / max(roughness * roughness, 0.02);
    float sin2h = max(1.0 - NdotH * NdotH, 0.0078125);
    return (2.0 + inv_r) * pow(sin2h, inv_r * 0.5) / (2.0 * PI);
}

float visibility_ashikhmin(float NdotV, float NdotL) {
    return 1.0 / max(4.0 * (NdotL + NdotV - NdotL * NdotV), 0.001);
}

// Full Rank 11 Extended PBR BRDF evaluation for one incoming radiance contribution
vec3 eval_pbr_brdf(vec3 N, vec3 V, vec3 L, vec3 radiance,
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

        vec3 base_spec = (NDF * G * F) / max(4.0 * NdotV * NdotL, 0.001);
        vec3 kD = (vec3(1.0) - F) * (1.0 - metallic);
        vec3 base_diff = kD * albedo / PI;

        // Sheen lobe (velvet grazing retro-reflection)
        vec3 sheen_lobe = vec3(0.0);
        if (sheen > 0.001) {
            float Ds = distribution_charlie(max(roughness, 0.2), NdotH);
            float Vs = visibility_ashikhmin(NdotV, NdotL);
            sheen_lobe = sheen * sheen_color * Ds * Vs;
            base_diff *= (1.0 - 0.35 * sheen);
        }

        // Dual-GGX Clearcoat top lobe
        vec3 coat_lobe = vec3(0.0);
        float coat_atten = 1.0;
        if (clearcoat > 0.001) {
            float cr = clamp(clearcoat_roughness, 0.04, 1.0);
            float Dc = distribution_ggx(N, H, cr);
            float Gc = geometry_smith(N, V, L, cr);
            float Fc = 0.04 + 0.96 * pow(clamp(1.0 - VdotH, 0.0, 1.0), 5.0);
            coat_lobe = vec3(clearcoat * (Dc * Gc * Fc) / max(4.0 * NdotV * NdotL, 0.001));
            coat_atten = 1.0 - clearcoat * Fc;
        }

        contrib += ((base_diff + base_spec + sheen_lobe) * coat_atten + coat_lobe) * radiance * NdotL;
    }

    // Wrap + backlit transmission subsurface scattering lobe
    if (subsurface > 0.001) {
        float wrap = max((dot(N, L) + 0.5) / 1.5, 0.0);
        vec3 back_dir = normalize(L + N * 0.45);
        float back_trans = pow(clamp(dot(V, -back_dir), 0.0, 1.0), 3.0);
        vec3 sss = subsurface * subsurface_color * albedo * ((wrap * 0.45 + back_trans * 0.75) / PI);
        contrib += sss * radiance * (1.0 - metallic);
    }

    return contrib;
}

float sample_shadow_pcf4_single(vec3 world_pos, vec3 N, vec3 L) {
    vec4 light_clip = ubo.light_view_proj * vec4(world_pos, 1.0);
    if (light_clip.w <= 0.0) return 1.0;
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
        vec2(-0.5, -0.5), vec2(0.5, -0.5), vec2(-0.5, 0.5), vec2(0.5, 0.5)
    );
    float vis = 0.0;
    for (int i = 0; i < 4; ++i) {
        float d = texture(shadow_map, uv + offsets[i] * texel).r;
        vis += (current_depth - bias <= d) ? 1.0 : 0.0;
    }
    return vis * 0.25;
}

float sample_csm_shadow(vec3 world_pos, float linear_depth, vec3 N, vec3 L) {
    if (lgt.csm_enabled == 2u) {
        return 1.0;
    }
    if (lgt.csm_enabled == 0u) {
        return sample_shadow_pcf4_single(world_pos, N, L);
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
    vec2 texel = vec2(1.0 / float(max(lgt.csm_shadow_res, 1u)));
    const vec2 offsets[4] = vec2[4](
        vec2(-0.5, -0.5), vec2(0.5, -0.5), vec2(-0.5, 0.5), vec2(0.5, 0.5)
    );
    float vis = 0.0;
    for (int i = 0; i < 4; ++i) {
        float d = texture(csm_shadow_map, vec3(uv + offsets[i] * texel, float(cascade))).r;
        vis += (current_depth - bias <= d) ? 1.0 : 0.0;
    }
    return vis * 0.25;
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
    vec2 min_uv = rect.xy + texel;
    vec2 max_uv = rect.xy + rect.zw - texel;
    vec2 atlas_uv = clamp(rect.xy + uv * rect.zw, min_uv, max_uv);
    float bias = max(base_bias * (1.0 - max(dot(N, L), 0.0)), base_bias * 0.25);

    const vec2 offsets[4] = vec2[4](
        vec2(-0.5, -0.5), vec2(0.5, -0.5), vec2(-0.5, 0.5), vec2(0.5, 0.5)
    );
    float vis = 0.0;
    for (int i = 0; i < 4; ++i) {
        vec2 suv = clamp(atlas_uv + offsets[i] * texel, min_uv, max_uv);
        float d = texture(local_shadow_atlas, suv).r;
        vis += (depth - bias <= d) ? 1.0 : 0.0;
    }
    return vis * 0.25;
}

uint select_point_shadow_face(vec3 light_to_frag) {
    vec3 a = abs(light_to_frag);
    if (a.x >= a.y && a.x >= a.z) return light_to_frag.x >= 0.0 ? 0u : 1u;
    if (a.y >= a.x && a.y >= a.z) return light_to_frag.y >= 0.0 ? 2u : 3u;
    return light_to_frag.z >= 0.0 ? 4u : 5u;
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
    GpuMaterialData mat = materials[in_material_id];

    vec4 albedo_sample = vec4(1.0);
    vec3 normal_ts = vec3(0.0, 0.0, 1.0);
    vec3 orm_tex = vec3(1.0, 1.0, 0.0);
    vec3 emissive_tex = vec3(0.0);

    if ((ubo.nextgen_flags & 1u) != 0u) {
        float lod_b = lgt.tex_lod_bias;
        albedo_sample = texture(bindless_textures[nonuniformEXT(mat.albedo_tex_idx)], in_uv, lod_b);
        vec3 n_raw = texture(bindless_textures[nonuniformEXT(mat.normal_tex_idx)], in_uv, lod_b).xyz;
        vec2 n_xy = n_raw.xy * 2.0 - 1.0;
        float n_z = (n_raw.z <= 0.001)
            ? sqrt(max(0.0, 1.0 - dot(n_xy, n_xy)))
            : (n_raw.z * 2.0 - 1.0);
        normal_ts = vec3(n_xy, n_z);
        orm_tex = texture(bindless_textures[nonuniformEXT(mat.orm_tex_idx)], in_uv, lod_b).rgb;
        emissive_tex = texture(bindless_textures[nonuniformEXT(mat.emissive_tex_idx)], in_uv, lod_b).rgb;
    }

    if (vt.enabled_fb_dims.x != 0u) {
        uint vt_slot = (mat.flags >> 16u) & 0xFFu;
        if (vt_slot > 0u) {
            albedo_sample = sample_virtual_texture(vt_slot, in_uv);
        }
    }

    uint alpha_mode = uint(mat.subsurface_color_mode.w + 0.5);
    float alpha = mat.base_color.a * in_instance_tint.a * albedo_sample.a;
    if (alpha_mode == 1u && alpha < mat.sheen_color_cutoff.w) {
        discard;
    }

    vec3 albedo = mat.base_color.rgb * in_instance_tint.rgb * albedo_sample.rgb;
    float ao = orm_tex.r;
    float roughness = clamp(mat.roughness * orm_tex.g, 0.045, 1.0);
    float metallic = (mat.orm_tex_idx != 2u)
        ? clamp(max(mat.metallic, orm_tex.b), 0.0, 1.0)
        : clamp(mat.metallic, 0.0, 1.0);

    vec3 geom_N = normalize(in_world_normal);
    vec3 T = normalize(in_world_tangent - geom_N * dot(geom_N, in_world_tangent));
    vec3 B = cross(geom_N, T);
    mat3 TBN = mat3(T, B, geom_N);
    vec3 N = (mat.normal_tex_idx != 1u) ? normalize(TBN * normal_ts) : geom_N;
    vec3 V = normalize(ubo.camera_pos.xyz - in_world_pos);
    vec3 R = reflect(-V, N);

    vec3 view_pos = (ubo.view * vec4(in_world_pos, 1.0)).xyz;
    float linear_depth = max(-view_pos.z, lgt.cluster_params.x);

    // 1. Directional Sun + 4-Cascade CSM / Rank 29 RT Soft Shadows
    vec3 L_sun = normalize(-ubo.sun_dir.xyz);
    vec2 screen_uv = gl_FragCoord.xy / max(vec2(float(ubo.width), float(ubo.height)), vec2(1.0));
    vec2 rt_shadow_s = ((ubo.nextgen_flags & 256u) != 0u)
        ? textureLod(rt_shadow_mask, screen_uv, 0.0).rg
        : vec2(1.0);
    float sun_shadow = ((ubo.nextgen_flags & 256u) != 0u)
        ? rt_shadow_s.r
        : sample_csm_shadow(in_world_pos, linear_depth, N, L_sun);
    vec3 sun_radiance = ubo.sun_color.rgb * ubo.sun_dir.w * sun_shadow;
    vec3 direct = eval_pbr_brdf(
        N, V, L_sun, sun_radiance,
        albedo, metallic, roughness,
        mat.clearcoat, mat.clearcoat_roughness,
        mat.sheen, mat.sheen_color_cutoff.rgb,
        mat.subsurface, mat.subsurface_color_mode.rgb);

    // 2. Clustered Forward+ Local Lights (Point, Spot, Rectangular Area)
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
            int shadow_slot = int(floor(ld.area_right.w + 0.5));

            if (ltype == 0u) {
                // Point light
                vec3 to_l = ld.pos_range.xyz - in_world_pos;
                float dist = length(to_l);
                float atten = smooth_dist_atten(dist, ld.pos_range.w);
                if (atten > 1e-5) {
                    vec3 L = to_l / max(dist, 1e-5);
                    float vis = 1.0;
                    if (shadow_slot >= 0) {
                        if ((ubo.nextgen_flags & 256u) != 0u && shadow_slot == 0) {
                            vis = rt_shadow_s.g;
                        } else {
                            uint face = select_point_shadow_face(in_world_pos - ld.pos_range.xyz);
                            vis = sample_local_atlas_shadow(uint(shadow_slot) + face, in_world_pos, N, L, ld.area_up.w);
                        }
                    }
                    direct += eval_pbr_brdf(
                        N, V, L, light_col * atten * vis,
                        albedo, metallic, roughness,
                        mat.clearcoat, mat.clearcoat_roughness,
                        mat.sheen, mat.sheen_color_cutoff.rgb,
                        mat.subsurface, mat.subsurface_color_mode.rgb);
                }
            } else if (ltype == 1u) {
                // Spot light
                vec3 to_l = ld.pos_range.xyz - in_world_pos;
                float dist = length(to_l);
                float atten = smooth_dist_atten(dist, ld.pos_range.w);
                if (atten > 1e-5) {
                    vec3 L = to_l / max(dist, 1e-5);
                    vec3 light_to_frag = -L;
                    float cd = dot(light_to_frag, normalize(ld.dir_type.xyz));
                    float cos_outer = ld.spot_area_params.y;
                    float cos_inner = max(ld.spot_area_params.x, cos_outer + 1e-4);
                    float cone_t = clamp((cd - cos_outer) / (cos_inner - cos_outer), 0.0, 1.0);
                    float cone = cone_t * cone_t * (3.0 - 2.0 * cone_t);
                    if (cone > 1e-5) {
                        float vis = 1.0;
                        if (shadow_slot >= 0) {
                            if ((ubo.nextgen_flags & 256u) != 0u && shadow_slot == 0) {
                                vis = rt_shadow_s.g;
                            } else {
                                vis = sample_local_atlas_shadow(uint(shadow_slot), in_world_pos, N, L, ld.area_up.w);
                            }
                        }
                        direct += eval_pbr_brdf(
                            N, V, L, light_col * atten * cone * vis,
                            albedo, metallic, roughness,
                            mat.clearcoat, mat.clearcoat_roughness,
                            mat.sheen, mat.sheen_color_cutoff.rgb,
                            mat.subsurface, mat.subsurface_color_mode.rgb);
                    }
                }
            } else {
                // Rectangular Area light (Karis representative-point evaluation)
                vec3 ln = normalize(ld.dir_type.xyz);
                vec3 lr = normalize(ld.area_right.xyz);
                vec3 lu = normalize(ld.area_up.xyz);
                float hw = max(ld.spot_area_params.x * 0.5, 0.01);
                float hh = max(ld.spot_area_params.y * 0.5, 0.01);

                // Project reflection ray onto area light plane and clamp to rect bounds
                float denom = dot(R, ln);
                vec3 plane_pt;
                if (abs(denom) > 1e-4) {
                    float t = dot(ld.pos_range.xyz - in_world_pos, ln) / denom;
                    if (t > 0.0) {
                        plane_pt = in_world_pos + R * t;
                    } else {
                        plane_pt = in_world_pos - ln * dot(in_world_pos - ld.pos_range.xyz, ln);
                    }
                } else {
                    plane_pt = in_world_pos - ln * dot(in_world_pos - ld.pos_range.xyz, ln);
                }
                vec3 local_pt = plane_pt - ld.pos_range.xyz;
                vec3 rep_pt = ld.pos_range.xyz +
                              lr * clamp(dot(local_pt, lr), -hw, hw) +
                              lu * clamp(dot(local_pt, lu), -hh, hh);

                vec3 to_rep = rep_pt - in_world_pos;
                float dist = length(to_rep);
                vec3 L = to_rep / max(dist, 1e-5);
                // Area lights emit primarily into the +ln hemisphere (soft two-sided floor for visibility)
                float emit_facing = max(dot(ln, -L), 0.15);
                float area_scale = clamp(ld.spot_area_params.x * ld.spot_area_params.y * 0.35, 0.25, 4.0);
                float atten = smooth_dist_atten(dist, ld.pos_range.w) * emit_facing * area_scale;
                if (atten > 1e-5) {
                    // Broaden specular roughness slightly by angular radius of the rectangle
                    float rect_rad = 0.5 * length(ld.spot_area_params.xy);
                    float area_rough = clamp(roughness + rect_rad / (2.0 * max(dist, 0.25) + rect_rad), 0.045, 1.0);
                    direct += eval_pbr_brdf(
                        N, V, L, light_col * atten,
                        albedo, metallic, area_rough,
                        mat.clearcoat, mat.clearcoat_roughness,
                        mat.sheen, mat.sheen_color_cutoff.rgb,
                        mat.subsurface, mat.subsurface_color_mode.rgb);
                }
            }
        }
    }

    // 3. Ambient / Split-Sum IBL + Optional DDGI / Legacy GI Probes
    vec3 ambient = vec3(0.0);
    if (lgt.ibl_enabled != 0u && lgt.fog_params.w > 0.0) {
        float NdotV = max(dot(N, V), 0.001);
        vec3 F0 = mix(vec3(0.04), albedo, metallic);
        vec3 F_ibl = fresnel_schlick_roughness(NdotV, F0, roughness);
        vec3 kD_ibl = (vec3(1.0) - F_ibl) * (1.0 - metallic);

        vec3 irradiance = texture(ibl_irradiance, N).rgb;
        vec3 diffuse_env = irradiance * lgt.fog_params.w;
        if (ddgi.flags_and_counts.x != 0u) {
            vec4 ddgi_s = sample_ddgi_irradiance(in_world_pos, N, V);
            diffuse_env = mix(diffuse_env, ddgi_s.rgb, ddgi_s.a);
        } else if ((ubo.nextgen_flags & 4u) != 0u) {
            vec3 gi_uvw = clamp((in_world_pos - ubo.gi_origin.xyz) / max(ubo.gi_extent.xyz, vec3(1e-3)), vec3(0.0), vec3(1.0));
            vec3 gi_irrad = texture(gi_probes, gi_uvw).rgb;
            irradiance = mix(irradiance, gi_irrad, 0.45);
            diffuse_env = irradiance * lgt.fog_params.w;
        }
        vec3 diffuse_ibl = diffuse_env * albedo;

        vec3 prefiltered = textureLod(ibl_prefilter, R, roughness * 4.0).rgb;
        vec2 brdf = texture(ibl_brdf_lut, vec2(NdotV, roughness)).rg;
        vec3 specular_ibl = prefiltered * (F_ibl * brdf.x + brdf.y) * lgt.fog_params.w;

        // Clearcoat IBL specular
        vec3 coat_ibl = vec3(0.0);
        float coat_atten = 1.0;
        if (mat.clearcoat > 0.001) {
            float cr = clamp(mat.clearcoat_roughness, 0.04, 1.0);
            vec3 coat_pref = textureLod(ibl_prefilter, R, cr * 4.0).rgb;
            vec2 coat_brdf = texture(ibl_brdf_lut, vec2(NdotV, cr)).rg;
            float Fc = 0.04 + 0.96 * pow(clamp(1.0 - NdotV, 0.0, 1.0), 5.0);
            coat_ibl = coat_pref * (Fc * coat_brdf.x + coat_brdf.y) * mat.clearcoat * lgt.fog_params.w;
            coat_atten = 1.0 - mat.clearcoat * Fc;
        }

        // Subtle grazing sheen IBL
        vec3 sheen_ibl = mat.sheen * mat.sheen_color_cutoff.rgb * diffuse_env * pow(clamp(1.0 - NdotV, 0.0, 1.0), 3.0) * 0.35;

        ambient = ((kD_ibl * diffuse_ibl + specular_ibl + sheen_ibl) * coat_atten + coat_ibl) * ao;
    } else {
        float hemi = 0.5 * N.y + 0.5;
        vec3 ground_col = ubo.ambient_color.rgb * 0.45;
        vec3 sky_col = ubo.ambient_color.rgb * 1.45;
        vec3 ambient_light = mix(ground_col, sky_col, hemi);
        if (ddgi.flags_and_counts.x != 0u) {
            vec4 ddgi_s = sample_ddgi_irradiance(in_world_pos, N, V);
            ambient_light = mix(ambient_light, ddgi_s.rgb, ddgi_s.a);
        } else if ((ubo.nextgen_flags & 4u) != 0u) {
            vec3 gi_uvw = clamp((in_world_pos - ubo.gi_origin.xyz) / max(ubo.gi_extent.xyz, vec3(1e-3)), vec3(0.0), vec3(1.0));
            vec3 gi_irrad = texture(gi_probes, gi_uvw).rgb;
            ambient_light = mix(ambient_light, gi_irrad, 0.7);
        }
        ambient = ambient_light * albedo * ao * (1.0 - metallic * 0.5);
    }

    vec3 emissive = (mat.emissive_tex_idx != 3u)
        ? (emissive_tex * max(mat.emissive, 1.0) + albedo * mat.emissive)
        : (albedo * mat.emissive);

    vec3 color = ambient + direct + emissive;

    // 4. Analytical Exponential Height Fog
    float fog_f = eval_height_fog(ubo.camera_pos.xyz, in_world_pos);
    color = mix(color, lgt.fog_color.rgb, fog_f);

    uint debug_mode = (ubo.nextgen_flags >> 24u) & 0xFFu;
    if (debug_mode != 0u) {
        if (debug_mode == 1u) {
            if ((ubo.nextgen_flags & (1u << 23u)) != 0u) {
                color = mix(vec3(0.18, 0.88, 1.0), vec3(0.95, 0.98, 1.0), 0.35 + 0.65 * max(N.y, 0.0));
            } else {
                vec3 g = abs(fract(in_world_pos * 2.0 - 0.5) - 0.5) / max(fwidth(in_world_pos * 2.0), vec3(1e-4));
                float line = 1.0 - clamp(min(min(g.x, g.y), g.z), 0.0, 1.0);
                color = mix(vec3(0.08, 0.11, 0.16), vec3(0.24, 0.92, 1.0), line);
            }
        } else if (debug_mode == 2u) {
            color = N * 0.5 + 0.5;
        } else if (debug_mode == 3u) {
            color = vec3(roughness);
        } else if (debug_mode == 4u) {
            color = mix(vec3(0.06, 0.09, 0.16), vec3(1.0, 0.92, 0.58), metallic);
        } else if (debug_mode == 5u) {
            color = pow(clamp(albedo, vec3(0.0), vec3(1.0)), vec3(1.0 / 2.2));
        } else if (debug_mode == 6u) {
            float vz = max(-(ubo.view * vec4(in_world_pos, 1.0)).z, 0.1);
            float d = clamp(1.0 - log2(vz / 0.1) / log2(200.0 / 0.1), 0.0, 1.0);
            color = vec3(d);
        } else if (debug_mode == 7u) {
            float vz = max(-(ubo.view * vec4(in_world_pos, 1.0)).z, 0.0);
            vec4 splits = (lgt.csm_enabled != 0u) ? lgt.csm_splits : vec4(12.0, 32.0, 80.0, 200.0);
            vec3 casc_col = vec3(0.96, 0.84, 0.18);
            if (vz <= splits.x)      casc_col = vec3(0.95, 0.22, 0.18);
            else if (vz <= splits.y) casc_col = vec3(0.20, 0.88, 0.28);
            else if (vz <= splits.z) casc_col = vec3(0.22, 0.48, 0.98);
            vec3 L_sun = normalize(-ubo.sun_dir.xyz);
            float sh = sample_csm_shadow(in_world_pos, vz, N, L_sun);
            color = casc_col * (0.55 + 0.45 * max(dot(N, L_sun), 0.15) * (0.45 + 0.55 * sh));
        } else if (debug_mode == 8u) {
            color = vec3(0.125, 0.0, 0.0);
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
            vec3 L_sun = normalize(-ubo.sun_dir.xyz);
            color = ccol * (0.62 + 0.38 * max(dot(N, L_sun), 0.15));
        } else if (debug_mode == 10u) {
            // 10u: DDGI / GI Probe Irradiance & Lattice
            vec3 orig = (ddgi.flags_and_counts.x != 0u) ? ddgi.grid_origin_enabled.xyz : ubo.gi_origin.xyz;
            vec3 sp = (ddgi.flags_and_counts.x != 0u)
                ? max(ddgi.probe_spacing_intensity.xyz, vec3(0.5))
                : vec3(max(ubo.gi_origin.w, 1.5));
            vec3 cell_f = abs(fract((in_world_pos - orig) / sp + 0.5) - 0.5);
            float grid_line = 1.0 - smoothstep(0.02, 0.06, min(min(cell_f.x, cell_f.y), cell_f.z));
            float node_glow = 1.0 - smoothstep(0.08, 0.16, length(cell_f));
            vec3 irr = vec3(0.0);
            if (ddgi.flags_and_counts.x != 0u) {
                irr = sample_ddgi_irradiance(in_world_pos, N, V).rgb;
            } else if ((ubo.nextgen_flags & 4u) != 0u) {
                vec3 gi_uvw = clamp((in_world_pos - ubo.gi_origin.xyz) / max(ubo.gi_extent.xyz, vec3(1e-3)), vec3(0.0), vec3(1.0));
                irr = texture(gi_probes, gi_uvw).rgb;
            } else {
                float hemi = 0.5 * N.y + 0.5;
                irr = mix(ubo.ambient_color.rgb * 0.65, ubo.ambient_color.rgb * 1.9 + vec3(0.14, 0.22, 0.30), hemi);
            }
            color = clamp(irr + vec3(0.12, 0.55, 0.68) * grid_line * 0.45 + vec3(0.35, 0.96, 0.88) * node_glow, 0.0, 1.0);
        } else if (debug_mode == 11u) {
            // 11u: Shader Complexity Heatmap (per-material normalized SPIR-V cost packed in mat.flags[24..31])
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
            vec3 L_sun = normalize(-ubo.sun_dir.xyz);
            color = heat * (0.82 + 0.18 * max(dot(N, L_sun), 0.15));
        } else if (debug_mode == 12u) {
            float em_l = dot(max(emissive, vec3(0.0)), vec3(0.2126, 0.7152, 0.0722));
            float r_pred = max(
                (alpha_mode == 1u) ? 0.72 : 0.0,
                max(clamp(em_l * 0.45, 0.0, 0.92), (roughness < 0.16) ? 0.30 : 0.0));
            vec3 c_lo = vec3(0.05, 0.12, 0.30);
            vec3 c_mid = vec3(0.10, 0.78, 0.85);
            vec3 c_hi = vec3(0.98, 0.30, 0.10);
            color = (r_pred < 0.45) ? mix(c_lo, c_mid, r_pred / 0.45) : mix(c_mid, c_hi, (r_pred - 0.45) / 0.55);
        }
    }

    out_hdr_color = vec4(color, 1.0);

    vec2 curr_ndc = in_curr_clip.xy / max(in_curr_clip.w, 1e-5);
    vec2 prev_ndc = in_prev_clip.xy / max(in_prev_clip.w, 1e-5);
    out_velocity = (curr_ndc - prev_ndc) * 0.5;
    out_normal_roughness = vec4(N * 0.5 + 0.5, roughness);

    float em_luma = dot(max(emissive, vec3(0.0)), vec3(0.2126, 0.7152, 0.0722));
    float reactive_alpha = (alpha_mode == 1u) ? 0.72 : 0.0;
    float reactive_emissive = clamp(em_luma * 0.45, 0.0, 0.92);
    float reactive_spec = (roughness < 0.14 && (metallic > 0.5 || mat.clearcoat > 0.25)) ? 0.22 : 0.0;
    out_reactive = clamp(max(reactive_alpha, max(reactive_emissive, reactive_spec)), 0.0, 1.0);
}
