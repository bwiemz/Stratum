#version 460
#extension GL_EXT_ray_tracing : require

const uint kMaxCascades = 4u;
const uint kMaxLocalShadowSlots = 16u;

struct ReflectionPayload {
    vec3 radiance;
    float hit_dist;
};

layout(location = 0) rayPayloadInEXT ReflectionPayload payload;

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
    vec4 refl_params; // w = sky_intensity
    vec4 denoise_params;
    uvec4 dims;
} rt;

layout(set = 0, binding = 12) uniform samplerCube ibl_prefilter;

void main() {
    vec3 dir = normalize(gl_WorldRayDirectionEXT);
    vec3 sky_col;
    if (lgt.ibl_enabled != 0u && lgt.fog_params.w > 0.0) {
        sky_col = textureLod(ibl_prefilter, dir, 0.5).rgb * lgt.fog_params.w;
    } else {
        float hemi = clamp(0.5 * dir.y + 0.5, 0.0, 1.0);
        vec3 horizon = mix(ubo.ambient_color.rgb * 0.55, vec3(0.32, 0.42, 0.58), 0.35);
        vec3 zenith = max(ubo.ambient_color.rgb * 1.45, vec3(0.08, 0.14, 0.26));
        sky_col = mix(horizon, zenith, pow(hemi, 0.7));
        vec3 L_sun = normalize(-ubo.sun_dir.xyz);
        float sun_glow = pow(max(dot(dir, L_sun), 0.0), 64.0);
        sky_col += ubo.sun_color.rgb * ubo.sun_dir.w * sun_glow * 0.5;
    }
    payload.radiance = sky_col * rt.refl_params.w;
    payload.hit_dist = -1.0;
}
