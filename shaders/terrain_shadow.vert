#version 460

layout(location = 0) in vec3 in_pos;

layout(push_constant) uniform TerrainShadowPush {
    mat4 mvp;
} pc;

void main() {
    gl_Position = pc.mvp * vec4(in_pos, 1.0);
}
