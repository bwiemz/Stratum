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

layout(set = 1, binding = 0) uniform sampler2D bindless_textures[1024];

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

void main() {
    GpuMaterialData mat = materials[in_material_id];

    vec3 albedo_tex = vec3(1.0);
    vec3 normal_ts = vec3(0.0, 0.0, 1.0);
    vec3 orm_tex = vec3(1.0, 1.0, 0.0);
    vec3 emissive_tex = vec3(0.0);

    if ((ubo.nextgen_flags & 1u) != 0u) {
        albedo_tex = texture(bindless_textures[nonuniformEXT(mat.albedo_tex_idx)], in_uv).rgb;
        vec3 n_raw = texture(bindless_textures[nonuniformEXT(mat.normal_tex_idx)], in_uv).xyz;
        vec2 n_xy = n_raw.xy * 2.0 - 1.0;
        float n_z = (n_raw.z <= 0.001)
            ? sqrt(max(0.0, 1.0 - dot(n_xy, n_xy)))
            : (n_raw.z * 2.0 - 1.0);
        normal_ts = vec3(n_xy, n_z);
        orm_tex = texture(bindless_textures[nonuniformEXT(mat.orm_tex_idx)], in_uv).rgb;
        emissive_tex = texture(bindless_textures[nonuniformEXT(mat.emissive_tex_idx)], in_uv).rgb;
    }

    vec3 albedo = mat.base_color.rgb * in_instance_tint.rgb * albedo_tex;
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
    vec3 L = normalize(-ubo.sun_dir.xyz);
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

    if ((ubo.nextgen_flags & 4u) != 0u) {
        vec3 gi_uvw = clamp((in_world_pos - ubo.gi_origin.xyz) / max(ubo.gi_extent.xyz, vec3(1e-3)), vec3(0.0), vec3(1.0));
        vec3 gi_irrad = texture(gi_probes, gi_uvw).rgb;
        ambient_light = mix(ambient_light, gi_irrad, 0.7);
    }

    vec3 ambient = ambient_light * albedo * ao * (1.0 - metallic * 0.5);
    vec3 emissive = (mat.emissive_tex_idx != 3u)
        ? (emissive_tex * max(mat.emissive, 1.0) + albedo * mat.emissive)
        : (albedo * mat.emissive);

    vec3 color = ambient + direct + emissive;
    out_hdr_color = vec4(color, 1.0);

    vec2 curr_ndc = in_curr_clip.xy / max(in_curr_clip.w, 1e-5);
    vec2 prev_ndc = in_prev_clip.xy / max(in_prev_clip.w, 1e-5);
    out_velocity = (curr_ndc - prev_ndc) * 0.5;
    out_normal_roughness = vec4(N * 0.5 + 0.5, roughness);
}
