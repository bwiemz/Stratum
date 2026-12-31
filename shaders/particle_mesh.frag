#version 460

layout(location = 0) in vec3 in_world_normal;
layout(location = 1) in vec4 in_color;
layout(location = 2) in vec3 in_world_pos;

layout(location = 0) out vec4 out_hdr_color;
layout(location = 1) out float out_reactive;
layout(location = 2) out float out_transparency;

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

layout(set = 0, binding = 2) uniform sampler2D depth_map;

void main() {
    vec2 screen_uv = gl_FragCoord.xy / vec2(float(max(ubo.width, 1u)), float(max(ubo.height, 1u)));
    screen_uv = clamp(screen_uv, vec2(0.0), vec2(1.0));
    float scene_depth = texture(depth_map, screen_uv).r;
    if (scene_depth < 0.99999 && gl_FragCoord.z >= scene_depth) {
        discard;
    }

    vec3 n_raw = in_world_normal;
    float n_ls = dot(n_raw, n_raw);
    vec3 n = (n_ls > 1e-12) ? (n_raw * inversesqrt(n_ls)) : vec3(0.0, 1.0, 0.0);

    vec3 l_raw = -ubo.sun_dir.xyz;
    float l_ls = dot(l_raw, l_raw);
    vec3 l = (l_ls > 1e-12) ? (l_raw * inversesqrt(l_ls)) : vec3(0.0, 1.0, 0.0);

    vec3 v_raw = ubo.camera_pos.xyz - in_world_pos;
    float v_ls = dot(v_raw, v_raw);
    vec3 v = (v_ls > 1e-12) ? (v_raw * inversesqrt(v_ls)) : vec3(0.0, 0.0, 1.0);

    float ndl = max(dot(n, l), 0.0);
    vec3 h_raw = l + v;
    float h_ls = dot(h_raw, h_raw);
    vec3 h = (h_ls > 1e-12) ? (h_raw * inversesqrt(h_ls)) : n;
    float spec = pow(max(dot(n, h), 0.0), 32.0);
    float fresnel = pow(max(1.0 - max(dot(n, v), 0.0), 0.0), 3.0);

    vec3 lit = in_color.rgb * (0.28 + 0.72 * ndl) * max(ubo.sun_color.rgb, vec3(0.4))
             + in_color.rgb * (0.35 + 0.85 * fresnel)
             + vec3(0.8) * spec;
    float alpha = clamp(in_color.a, 0.0, 1.0);
    if (alpha <= 0.001) {
        discard;
    }
    out_hdr_color = vec4(lit, alpha);
    out_reactive = clamp(alpha * 0.9, 0.0, 1.0);
    out_transparency = alpha;
}
