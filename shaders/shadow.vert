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
} ubo;

layout(std430, set = 0, binding = 1) readonly buffer InstanceBuffer {
    GpuInstanceData instances[];
};

layout(std430, set = 0, binding = 2) readonly buffer ShadowVisibleBuffer {
    uint shadow_visible_instances[];
};

void main() {
    uint inst_idx = shadow_visible_instances[gl_InstanceIndex];
    GpuInstanceData inst = instances[inst_idx];

    vec3 world_pos = vec3(
        dot(inst.row0.xyz, in_pos) + inst.row0.w,
        dot(inst.row1.xyz, in_pos) + inst.row1.w,
        dot(inst.row2.xyz, in_pos) + inst.row2.w
    );

    gl_Position = ubo.light_view_proj * vec4(world_pos, 1.0);
}
