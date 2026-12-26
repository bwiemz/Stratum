#version 460

layout(location = 0) in vec3 in_pos;
layout(location = 1) in uint in_normal_oct;
layout(location = 2) in uint in_tangent_oct;
layout(location = 3) in uint in_uv_packed;

layout(location = 0) out vec3 out_world_pos;
layout(location = 1) out vec3 out_world_normal;
layout(location = 2) out vec3 out_world_tangent;
layout(location = 3) out vec2 out_uv;
layout(location = 4) flat out uint out_material_id;
layout(location = 5) out vec4 out_instance_tint;
layout(location = 6) out vec4 out_curr_clip;
layout(location = 7) out vec4 out_prev_clip;

struct GpuInstanceData {
    vec4 row0;
    vec4 row1;
    vec4 row2;
    uint mesh_id;
    uint material_id;
    uint color_rgba8;
    uint flags;
};

struct GpuPrevTransform {
    vec4 row0;
    vec4 row1;
    vec4 row2;
    vec4 pad;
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

layout(std430, set = 0, binding = 1) readonly buffer InstanceBuffer {
    GpuInstanceData instances[];
};

layout(std430, set = 0, binding = 2) readonly buffer MainVisibleBuffer {
    uint main_visible_instances[];
};

layout(std430, set = 0, binding = 6) readonly buffer PrevInstanceBuffer {
    GpuPrevTransform prev_instances[];
};

vec3 decode_oct_snorm16x2(uint packed_val) {
    vec2 e = unpackSnorm2x16(packed_val);
    vec3 v = vec3(e.x, e.y, 1.0 - abs(e.x) - abs(e.y));
    if (v.z < 0.0) {
        vec2 s = vec2(v.x >= 0.0 ? 1.0 : -1.0, v.y >= 0.0 ? 1.0 : -1.0);
        v.xy = (1.0 - abs(v.yx)) * s;
    }
    return normalize(v);
}

void main() {
    uint inst_idx = main_visible_instances[gl_InstanceIndex];
    GpuInstanceData inst = instances[inst_idx];
    GpuPrevTransform prev_inst = prev_instances[inst_idx];

    vec3 world_pos = vec3(
        dot(inst.row0.xyz, in_pos) + inst.row0.w,
        dot(inst.row1.xyz, in_pos) + inst.row1.w,
        dot(inst.row2.xyz, in_pos) + inst.row2.w
    );
    vec3 prev_world_pos = vec3(
        dot(prev_inst.row0.xyz, in_pos) + prev_inst.row0.w,
        dot(prev_inst.row1.xyz, in_pos) + prev_inst.row1.w,
        dot(prev_inst.row2.xyz, in_pos) + prev_inst.row2.w
    );

    mat3 model3 = mat3(
        vec3(inst.row0.x, inst.row1.x, inst.row2.x),
        vec3(inst.row0.y, inst.row1.y, inst.row2.y),
        vec3(inst.row0.z, inst.row1.z, inst.row2.z)
    );
    mat3 normal_mat = transpose(inverse(model3));

    vec3 local_n = decode_oct_snorm16x2(in_normal_oct);
    vec3 local_t = decode_oct_snorm16x2(in_tangent_oct);

    vec3 wn = normalize(normal_mat * local_n);
    vec3 wt = normalize(model3 * local_t);
    wt = normalize(wt - wn * dot(wn, wt));

    out_world_pos = world_pos;
    out_world_normal = wn;
    out_world_tangent = wt;
    out_uv = unpackHalf2x16(in_uv_packed);
    out_material_id = inst.material_id;
    out_instance_tint = unpackUnorm4x8(inst.color_rgba8);
    out_curr_clip = ubo.view_proj * vec4(world_pos, 1.0);
    out_prev_clip = ubo.prev_view_proj * vec4(prev_world_pos, 1.0);

    gl_Position = ubo.jittered_view_proj * vec4(world_pos, 1.0);
}
