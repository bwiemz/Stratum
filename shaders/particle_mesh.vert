#version 460

layout(location = 0) in vec3 in_pos;
layout(location = 1) in vec3 in_normal;

layout(location = 0) out vec3 out_world_normal;
layout(location = 1) out vec4 out_color;
layout(location = 2) out vec3 out_world_pos;

struct GpuMeshParticleInstance {
    vec4 pos_scale; // xyz = world pos, w = uniform scale
    vec4 rot_quat;  // xyzw quaternion
    vec4 color;     // rgba tint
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

layout(std430, set = 0, binding = 1) readonly buffer MeshInstanceBuffer {
    GpuMeshParticleInstance instances[];
};

vec3 rotate_by_quat(vec4 q, vec3 v) {
    vec3 u = q.xyz;
    float s = q.w;
    return 2.0 * dot(u, v) * u + (s * s - dot(u, u)) * v + 2.0 * s * cross(u, v);
}

void main() {
    GpuMeshParticleInstance inst = instances[uint(gl_InstanceIndex)];
    float scale = max(inst.pos_scale.w, 0.001);
    vec3 local_p = in_pos * scale;
    vec3 world_p = inst.pos_scale.xyz + rotate_by_quat(inst.rot_quat, local_p);
    vec3 world_n = normalize(rotate_by_quat(inst.rot_quat, in_normal));
    out_world_normal = world_n;
    out_world_pos = world_p;
    out_color = inst.color;
    gl_Position = ubo.jittered_view_proj * vec4(world_p, 1.0);
}
