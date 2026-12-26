#version 460

layout(location = 0) in vec3 in_pos;
layout(location = 1) in uint in_color;

layout(push_constant) uniform GizmoPush {
    mat4 view_proj;
} pc;

layout(location = 0) out vec4 out_color;

void main() {
    gl_Position = pc.view_proj * vec4(in_pos, 1.0);
    out_color = unpackUnorm4x8(in_color);
}
