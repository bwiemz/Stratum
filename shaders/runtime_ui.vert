#version 460

layout(location = 0) in vec2 in_pos;
layout(location = 1) in vec2 in_uv;
layout(location = 2) in uint in_color;
layout(location = 3) in uint in_flags;

layout(push_constant) uniform RuntimeUiPush {
    vec2 inv_viewport;
} pc;

layout(location = 0) out vec2 out_uv;
layout(location = 1) out vec4 out_color;
layout(location = 2) flat out uint out_flags;

void main() {
    vec2 ndc = (in_pos * pc.inv_viewport) * 2.0 - 1.0;
    gl_Position = vec4(ndc, 0.0, 1.0);
    out_uv = in_uv;
    out_color = unpackUnorm4x8(in_color);
    out_flags = in_flags;
}
