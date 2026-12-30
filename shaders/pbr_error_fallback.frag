#version 460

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

void main() {
    vec2 cell = floor(in_uv * 10.0) + floor(in_world_pos.xz * 2.0);
    float checker = mod(cell.x + cell.y, 2.0);
    vec3 magenta = vec3(1.0, 0.06, 0.82);
    vec3 dark = vec3(0.06, 0.03, 0.08);
    vec3 N = normalize(in_world_normal);
    float shade = 0.72 + 0.28 * max(N.y, 0.0);
    vec3 color = mix(dark, magenta, checker) * shade;

    out_hdr_color = vec4(color, 1.0);
    //ERR_FB_MRT_BEGIN
    vec2 curr_ndc = in_curr_clip.xy / max(in_curr_clip.w, 1e-5);
    vec2 prev_ndc = in_prev_clip.xy / max(in_prev_clip.w, 1e-5);
    out_velocity = (curr_ndc - prev_ndc) * 0.5;
    out_normal_roughness = vec4(N * 0.5 + 0.5, 0.5);
    out_reactive = 0.25;
    //ERR_FB_MRT_END
}
