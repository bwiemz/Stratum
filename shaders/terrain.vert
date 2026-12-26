#version 460

layout(location = 0) in vec3 in_pos;
layout(location = 1) in vec3 in_normal;
layout(location = 2) in vec2 in_uv;
layout(location = 3) in vec4 in_splat;

layout(location = 0) out vec3 out_world_pos;
layout(location = 1) out vec3 out_world_normal;
layout(location = 2) out vec2 out_uv;
layout(location = 3) out vec4 out_splat;
layout(location = 4) out vec4 out_curr_clip;
layout(location = 5) out vec4 out_prev_clip;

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

layout(std140, set = 2, binding = 0) uniform TerrainUBO {
    mat4 model;
    vec4 layer_albedo[4];
    vec4 layer_pbr[4]; // x=roughness, y=metallic, z=tiling, w=float(bindless_tex_slot)
} terrain_ubo;

void main() {
    vec4 world_pos4 = terrain_ubo.model * vec4(in_pos, 1.0);
    vec3 world_pos = world_pos4.xyz;
    vec3 world_nrm = normalize(mat3(terrain_ubo.model) * in_normal);

    out_world_pos = world_pos;
    out_world_normal = world_nrm;
    out_uv = in_uv;
    out_splat = in_splat;

    vec4 curr_clip = ubo.view_proj * vec4(world_pos, 1.0);
    vec4 prev_clip = ubo.prev_view_proj * vec4(world_pos, 1.0);
    out_curr_clip = curr_clip;
    out_prev_clip = prev_clip;

    mat4 vp = ((ubo.nextgen_flags & 64u) != 0u) ? ubo.jittered_view_proj : ubo.view_proj;
    gl_Position = vp * vec4(world_pos, 1.0);
}
