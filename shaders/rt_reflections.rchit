#version 460
#extension GL_EXT_ray_tracing : require
#extension GL_EXT_ray_query : require
#extension GL_EXT_nonuniform_qualifier : require

const uint kMaxCascades = 4u;
const uint kMaxLocalShadowSlots = 16u;
const float PI = 3.14159265359;

struct ReflectionPayload {
    vec3 radiance;
    float hit_dist;
};

layout(location = 0) rayPayloadInEXT ReflectionPayload payload;
hitAttributeEXT vec2 attribs;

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

struct GpuRtInstanceDesc {
    vec4 normal_row0;
    vec4 normal_row1;
    vec4 normal_row2;
    uint index_offset;
    int vertex_offset;
    uint material_id;
    uint flags;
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

layout(std140, set = 0, binding = 1) uniform LightingUBO {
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
    uint pad;
} lgt;

layout(std140, set = 0, binding = 2) uniform RtUBO {
    uvec4 flags_and_samples;
    vec4 shadow_params;
    vec4 refl_params;
    vec4 denoise_params;
    uvec4 dims;
} rt;

layout(set = 0, binding = 3) uniform accelerationStructureEXT tlas;
layout(std430, set = 0, binding = 7) readonly buffer VertexBuffer {
    uint vertex_words[];
};
layout(std430, set = 0, binding = 8) readonly buffer IndexBuffer {
    uint indices[];
};
layout(std430, set = 0, binding = 9) readonly buffer MaterialBuffer {
    GpuMaterialData materials[];
};
layout(std430, set = 0, binding = 10) readonly buffer RtInstanceDescBuffer {
    GpuRtInstanceDesc inst_descs[];
};
layout(std430, set = 0, binding = 11) readonly buffer LightBuffer {
    GpuLightData lights[];
};
layout(set = 0, binding = 13) uniform samplerCube ibl_irradiance;

layout(set = 1, binding = 0) uniform sampler2D bindless_textures[1024];

vec3 decode_oct_snorm16x2(uint packed_val) {
    vec2 e = unpackSnorm2x16(packed_val);
    vec3 v = vec3(e.x, e.y, 1.0 - abs(e.x) - abs(e.y));
    if (v.z < 0.0) {
        vec2 s = vec2(v.x >= 0.0 ? 1.0 : -1.0, v.y >= 0.0 ? 1.0 : -1.0);
        v.xy = (1.0 - abs(v.yx)) * s;
    }
    return normalize(v);
}

float smooth_dist_atten(float dist, float range) {
    if (range <= 1e-5 || dist >= range) return 0.0;
    float r = dist / range;
    float r2 = r * r;
    float w = max(1.0 - r2 * r2, 0.0);
    return (w * w) / (dist * dist + 1.0);
}

void main() {
    GpuRtInstanceDesc idesc = inst_descs[gl_InstanceCustomIndexEXT];
    uint base_idx = idesc.index_offset + uint(gl_PrimitiveID) * 3u;
    uint v0 = uint(int(indices[base_idx + 0u]) + idesc.vertex_offset);
    uint v1 = uint(int(indices[base_idx + 1u]) + idesc.vertex_offset);
    uint v2 = uint(int(indices[base_idx + 2u]) + idesc.vertex_offset);

    vec3 bary = vec3(1.0 - attribs.x - attribs.y, attribs.x, attribs.y);

    vec3 n0 = decode_oct_snorm16x2(vertex_words[v0 * 6u + 3u]);
    vec3 n1 = decode_oct_snorm16x2(vertex_words[v1 * 6u + 3u]);
    vec3 n2 = decode_oct_snorm16x2(vertex_words[v2 * 6u + 3u]);
    vec3 local_n = normalize(n0 * bary.x + n1 * bary.y + n2 * bary.z);

    vec3 wn = vec3(
        dot(idesc.normal_row0.xyz, local_n),
        dot(idesc.normal_row1.xyz, local_n),
        dot(idesc.normal_row2.xyz, local_n));
    float wn_len2 = dot(wn, wn);
    wn = (wn_len2 > 1e-10) ? (wn * inversesqrt(wn_len2)) : vec3(0.0, 1.0, 0.0);
    if (gl_HitKindEXT == gl_HitKindBackFacingTriangleEXT) {
        wn = -wn;
    }

    vec2 uv0 = unpackHalf2x16(vertex_words[v0 * 6u + 5u]);
    vec2 uv1 = unpackHalf2x16(vertex_words[v1 * 6u + 5u]);
    vec2 uv2 = unpackHalf2x16(vertex_words[v2 * 6u + 5u]);
    vec2 uv = uv0 * bary.x + uv1 * bary.y + uv2 * bary.z;

    GpuMaterialData mat = materials[idesc.material_id];
    vec3 albedo = mat.base_color.rgb;
    vec3 emissive_tex = vec3(0.0);
    if ((ubo.nextgen_flags & 1u) != 0u) {
        albedo *= textureLod(bindless_textures[nonuniformEXT(mat.albedo_tex_idx)], uv, 1.0).rgb;
        if (mat.emissive_tex_idx != 3u) {
            emissive_tex = textureLod(bindless_textures[nonuniformEXT(mat.emissive_tex_idx)], uv, 1.0).rgb;
        }
    }

    vec3 hit_pos = gl_WorldRayOriginEXT + gl_WorldRayDirectionEXT * gl_HitTEXT;
    vec3 V = normalize(-gl_WorldRayDirectionEXT);
    vec3 L_sun = normalize(-ubo.sun_dir.xyz);
    float ndotl = max(dot(wn, L_sun), 0.0);

    // Inline 1-ray hardware shadow check for reflected surface
    float sun_vis = 1.0;
    if (ndotl > 0.002 && lgt.csm_enabled != 2u) {
        rayQueryEXT srq;
        rayQueryInitializeEXT(
            srq, tlas,
            gl_RayFlagsTerminateOnFirstHitEXT | gl_RayFlagsOpaqueEXT,
            0x02u,
            hit_pos + wn * 0.03,
            0.002,
            L_sun,
            max(rt.shadow_params.z, 1.0));
        while (rayQueryProceedEXT(srq)) {}
        if (rayQueryGetIntersectionTypeEXT(srq, true) != gl_RayQueryCommittedIntersectionNoneEXT) {
            sun_vis = 0.0;
        }
    }

    vec3 direct = (albedo / PI) * (ubo.sun_color.rgb * ubo.sun_dir.w * ndotl * sun_vis);

    // Subtle specular highlight on hit surface
    if (ndotl > 0.002 && sun_vis > 0.5) {
        vec3 H = normalize(V + L_sun);
        float spec_pow = mix(96.0, 6.0, clamp(mat.roughness, 0.04, 1.0));
        float spec = pow(max(dot(wn, H), 0.0), spec_pow) * (0.04 + 0.5 * mat.metallic);
        direct += ubo.sun_color.rgb * ubo.sun_dir.w * spec;
    }

    // Local point/spot/area lights (up to 8 nearest)
    uint n_lights = min(lgt.light_count, 8u);
    for (uint li = 0u; li < n_lights; ++li) {
        GpuLightData ld = lights[li];
        vec3 to_l = ld.pos_range.xyz - hit_pos;
        float dist = length(to_l);
        float atten = smooth_dist_atten(dist, ld.pos_range.w);
        if (atten <= 1e-5) continue;
        vec3 L = to_l / max(dist, 1e-5);
        float nl = max(dot(wn, L), 0.0);
        if (nl <= 0.0) continue;
        uint ltype = uint(ld.dir_type.w + 0.5);
        float cone = 1.0;
        if (ltype == 1u) {
            float cd = dot(-L, normalize(ld.dir_type.xyz));
            float cos_outer = ld.spot_area_params.y;
            float cos_inner = max(ld.spot_area_params.x, cos_outer + 1e-4);
            float t = clamp((cd - cos_outer) / (cos_inner - cos_outer), 0.0, 1.0);
            cone = t * t * (3.0 - 2.0 * t);
        }
        direct += (albedo / PI) * (ld.color_intensity.rgb * ld.color_intensity.w * atten * cone * nl);
    }

    vec3 ambient;
    if (lgt.ibl_enabled != 0u && lgt.fog_params.w > 0.0) {
        ambient = textureLod(ibl_irradiance, wn, 0.0).rgb * lgt.fog_params.w * albedo * (1.0 - mat.metallic * 0.5);
    } else {
        float hemi = 0.5 * wn.y + 0.5;
        ambient = mix(ubo.ambient_color.rgb * 0.45, ubo.ambient_color.rgb * 1.45, hemi) * albedo;
    }

    vec3 emissive = (mat.emissive_tex_idx != 3u)
        ? (emissive_tex * max(mat.emissive, 1.0) + albedo * mat.emissive)
        : (albedo * mat.emissive);

    payload.radiance = ambient + direct + emissive;
    payload.hit_dist = gl_HitTEXT;
}
