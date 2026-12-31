#version 460

layout(location = 0) in vec2 in_uv;
layout(location = 1) in vec4 in_color;
layout(location = 2) in float in_soft_fade;
layout(location = 3) in float in_is_ribbon;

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

layout(set = 0, binding = 3) uniform sampler2D depth_map;
layout(set = 1, binding = 0) uniform sampler2D bindless_textures[1024];

layout(push_constant) uniform ParticleDrawPush {
    mat4 emitter_model;
    uint mode;
    uint base_slot;
    uint tex_slot;
    uint blend_mode;
    float soft_fade_dist;
    uint local_space;
    uint pad0;
    uint pad1;
} pc;

float linearize_depth(vec2 uv, float depth) {
    vec4 clip = vec4(uv * 2.0 - 1.0, depth, 1.0);
    vec4 vp = ubo.inv_proj * clip;
    return -vp.z / max(vp.w, 1e-6);
}

void main() {
    vec2 screen_uv = gl_FragCoord.xy / vec2(float(max(ubo.width, 1u)), float(max(ubo.height, 1u)));
    screen_uv = clamp(screen_uv, vec2(0.0), vec2(1.0));
    float scene_depth = texture(depth_map, screen_uv).r;
    float frag_depth = gl_FragCoord.z;

    if (scene_depth < 0.99999 && frag_depth >= scene_depth) {
        discard;
    }

    float soft_fade = 1.0;
    if (scene_depth < 0.99999 && in_soft_fade > 1e-4) {
        float scene_z = linearize_depth(screen_uv, scene_depth);
        float frag_z = linearize_depth(screen_uv, frag_depth);
        float diff = scene_z - frag_z;
        if (diff <= 0.0) {
            discard;
        }
        float f = clamp(diff / in_soft_fade, 0.0, 1.0);
        soft_fade = f * f * (3.0 - 2.0 * f);
    }

    vec3 rgb = in_color.rgb;
    float alpha = in_color.a;

    if (in_is_ribbon > 0.5) {
        float edge = 1.0 - abs(in_uv.y * 2.0 - 1.0);
        float mask = smoothstep(0.0, 0.45, edge);
        float scroll_u = fract(in_uv.x);
        float pulse = 0.72 + 0.28 * sin(scroll_u * 6.28318530718 * 3.0);
        float core = (pc.blend_mode == 0u) ? ((1.0 + 1.15 * smoothstep(0.35, 1.0, edge)) * pulse) : pulse;
        rgb *= core;
        alpha *= mask * soft_fade;
    } else if (pc.tex_slot == 0u) {
        vec2 d = in_uv * 2.0 - 1.0;
        float r2 = dot(d, d);
        if (r2 >= 1.0) {
            discard;
        }
        float r = sqrt(r2);
        float radial = smoothstep(1.0, 0.12, r);
        float hot_core = (pc.blend_mode == 0u) ? (1.0 + 1.1 * smoothstep(0.55, 0.0, r)) : 1.0;
        rgb *= hot_core;
        alpha *= radial * soft_fade;
    } else {
        vec4 texel = texture(bindless_textures[pc.tex_slot], in_uv);
        rgb *= texel.rgb;
        alpha *= texel.a * soft_fade;
    }

    if (alpha <= 0.001) {
        discard;
    }

    float clamped_a = clamp(alpha, 0.0, 1.0);
    float p_luma = dot(max(rgb, vec3(0.0)), vec3(0.2126, 0.7152, 0.0722));
    out_hdr_color = vec4(rgb, clamped_a);
    // Additive sparks & alpha smoke both emit real GPU reactive + transparency masks to prevent ghosting
    float add_w = (pc.blend_mode == 0u) ? clamp(p_luma * 0.55, 0.0, 1.0) : 0.0;
    out_reactive = clamp(max(clamped_a * 0.92, add_w), 0.0, 1.0);
    out_transparency = clamp(max(clamped_a, add_w * 0.75), 0.0, 1.0);
}
