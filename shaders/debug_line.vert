#version 460

layout(location = 0) in vec3 in_pos;
layout(location = 1) in uint in_color;

layout(location = 0) out vec4 out_color;

layout(push_constant) uniform DebugLinePush {
    mat4 view_proj;
} pc;

void main() {
    gl_Position = pc.view_proj * vec4(in_pos, 1.0);
    out_color = vec4(
        float((in_color >> 0u) & 0xFFu) / 255.0,
        float((in_color >> 8u) & 0xFFu) / 255.0,
        float((in_color >> 16u) & 0xFFu) / 255.0,
        float((in_color >> 24u) & 0xFFu) / 255.0
    );
}
