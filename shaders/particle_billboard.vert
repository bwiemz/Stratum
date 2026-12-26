#version 460

layout(location = 0) out vec2 out_uv;
layout(location = 1) out vec4 out_color;
layout(location = 2) out float out_soft_fade;
layout(location = 3) out float out_is_ribbon;

struct GpuParticle {
    vec4 pos_age;
    vec4 vel_lifetime;
    vec4 color;
    vec4 size_rot_ang_flags;
};

struct RibbonVertex {
    vec3 position;
    float u;
    vec4 color;
    float v;
    float soft_fade;
    uint blend_mode;
    uint pad;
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

layout(std430, set = 0, binding = 1) readonly buffer ParticlePoolBuffer {
    GpuParticle particles[];
};

layout(std430, set = 0, binding = 2) readonly buffer RibbonVertexBuffer {
    RibbonVertex ribbon_verts[];
};

layout(push_constant) uniform ParticleDrawPush {
    mat4 emitter_model;
    uint mode;           // 0 = billboard quad, 1 = ribbon strip vertex
    uint base_slot;
    uint tex_slot;
    uint blend_mode;
    float soft_fade_dist;
    uint local_space;
    uint pad0;
    uint pad1;
} pc;

const vec2 kQuadCorners[6] = vec2[6](
    vec2(-0.5, -0.5),
    vec2( 0.5, -0.5),
    vec2( 0.5,  0.5),
    vec2(-0.5, -0.5),
    vec2( 0.5,  0.5),
    vec2(-0.5,  0.5)
);

const vec2 kQuadUvs[6] = vec2[6](
    vec2(0.0, 1.0),
    vec2(1.0, 1.0),
    vec2(1.0, 0.0),
    vec2(0.0, 1.0),
    vec2(1.0, 0.0),
    vec2(0.0, 0.0)
);

void main() {
    if (pc.mode == 1u) {
        RibbonVertex rv = ribbon_verts[uint(gl_VertexIndex)];
        out_uv = vec2(rv.u, rv.v);
        out_color = rv.color;
        out_soft_fade = rv.soft_fade;
        out_is_ribbon = 1.0;
        gl_Position = ubo.jittered_view_proj * vec4(rv.position, 1.0);
        return;
    }

    uint slot = pc.base_slot + uint(gl_InstanceIndex);
    GpuParticle p = particles[slot];
    if (p.vel_lifetime.w <= 0.0 || p.size_rot_ang_flags.x <= 0.0 || p.color.a <= 0.001) {
        out_uv = vec2(0.0);
        out_color = vec4(0.0);
        out_soft_fade = 0.0;
        out_is_ribbon = 0.0;
        gl_Position = vec4(2.0, 2.0, 2.0, 1.0);
        return;
    }

    uint vid = uint(gl_VertexIndex) % 6u;
    vec2 corner = kQuadCorners[vid];
    float rot = p.size_rot_ang_flags.y;
    float c = cos(rot);
    float s = sin(rot);
    vec2 rotated = vec2(corner.x * c - corner.y * s, corner.x * s + corner.y * c) * p.size_rot_ang_flags.x;

    vec3 center = p.pos_age.xyz;
    if (pc.local_space != 0u) {
        center = (pc.emitter_model * vec4(center, 1.0)).xyz;
    }

    vec3 cam_right = vec3(ubo.view[0][0], ubo.view[1][0], ubo.view[2][0]);
    vec3 cam_up    = vec3(ubo.view[0][1], ubo.view[1][1], ubo.view[2][1]);
    vec3 world_pos = center + cam_right * rotated.x + cam_up * rotated.y;

    out_uv = kQuadUvs[vid];
    out_color = p.color;
    out_soft_fade = pc.soft_fade_dist;
    out_is_ribbon = 0.0;
    gl_Position = ubo.jittered_view_proj * vec4(world_pos, 1.0);
}
