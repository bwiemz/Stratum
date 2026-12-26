#version 460

layout(location = 0) in vec3 in_pos;

struct GpuInstanceData {
    vec4 row0;
    vec4 row1;
    vec4 row2;
    uint mesh_id;
    uint material_id;
    uint color_rgba8;
    uint flags;
};

layout(push_constant) uniform ShadowMatrixPush {
    mat4 light_vp;
} pc;

layout(std430, set = 0, binding = 1) readonly buffer InstanceBuffer {
    GpuInstanceData instances[];
};

void main() {
    GpuInstanceData inst = instances[gl_InstanceIndex];
    vec3 world_pos = vec3(
        dot(inst.row0.xyz, in_pos) + inst.row0.w,
        dot(inst.row1.xyz, in_pos) + inst.row1.w,
        dot(inst.row2.xyz, in_pos) + inst.row2.w
    );
    gl_Position = pc.light_vp * vec4(world_pos, 1.0);
}
