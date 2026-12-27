#version 460

layout(location = 0) out vec3 out_world_pos;
layout(location = 1) out vec3 out_tangent;
layout(location = 2) out vec3 out_normal;
layout(location = 3) out vec2 out_t_side;
layout(location = 4) out float out_strand_seed;
layout(location = 5) flat out uint out_mat_idx;
layout(location = 6) out vec4 out_curr_clip;
layout(location = 7) out vec4 out_prev_clip;

struct GpuHairRibbonVertex {
    vec4 curr_pos_width; // xyz = current world pos, w = half ribbon width
    vec4 prev_pos_t;     // xyz = prev-frame world pos, w = t in [0..1]
    vec4 tangent_seed;   // xyz = unit strand tangent, w = per-strand variation [0..1]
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

layout(std430, set = 1, binding = 0) readonly buffer HairRibbonBuffer {
    GpuHairRibbonVertex ribbon_verts[];
};

layout(push_constant) uniform HairDrawPC {
    uint base_vertex_offset;
    uint points_per_strand;
    uint material_idx;
    uint strand_count;
} pc;

vec3 safe_normalize(vec3 v, vec3 fb) {
    float l2 = dot(v, v);
    if (l2 <= 1e-12) return fb;
    return v * inversesqrt(l2);
}

void main() {
    uint segs_per_strand = max(pc.points_per_strand - 1u, 1u);
    uint quad_idx = uint(gl_VertexIndex) / 6u;
    uint corner = uint(gl_VertexIndex) - quad_idx * 6u;

    uint strand_idx = quad_idx / segs_per_strand;
    uint seg_idx = quad_idx - strand_idx * segs_per_strand;

    // 2 triangles per quad: (0,1,2), (2,1,3) -> (k, -1), (k, +1), (k+1, -1), (k+1, +1)
    uint pt_off = (corner == 2u || corner == 3u || corner == 5u) ? 1u : 0u;
    float side = (corner == 1u || corner == 4u || corner == 5u) ? 1.0 : -1.0;

    uint v_idx = pc.base_vertex_offset + strand_idx * pc.points_per_strand + seg_idx + pt_off;
    GpuHairRibbonVertex rv = ribbon_verts[v_idx];

    vec3 center = rv.curr_pos_width.xyz;
    float half_w = rv.curr_pos_width.w;
    vec3 prev_center = rv.prev_pos_t.xyz;
    float t_root_tip = rv.prev_pos_t.w;
    vec3 T = safe_normalize(rv.tangent_seed.xyz, vec3(0.0, -1.0, 0.0));

    vec3 view_dir = safe_normalize(ubo.camera_pos.xyz - center, vec3(0.0, 0.0, 1.0));
    vec3 side_vec = cross(T, view_dir);
    if (dot(side_vec, side_vec) <= 1e-8) {
        vec3 fallback_ref = (abs(T.y) < 0.9) ? vec3(0.0, 1.0, 0.0) : vec3(1.0, 0.0, 0.0);
        side_vec = cross(T, fallback_ref);
    }
    side_vec = safe_normalize(side_vec, vec3(1.0, 0.0, 0.0));

    vec3 world_pos = center + side_vec * (side * half_w);
    vec3 prev_world_pos = prev_center + side_vec * (side * half_w);

    // Cylindrical hair ribbon normal (front-facing center + curved edges)
    vec3 face_n = safe_normalize(cross(side_vec, T), view_dir);
    if (dot(face_n, view_dir) < 0.0) face_n = -face_n;
    vec3 cyl_n = safe_normalize(face_n * 0.78 + side_vec * (side * 0.62), face_n);

    out_world_pos = world_pos;
    out_tangent = T;
    out_normal = cyl_n;
    out_t_side = vec2(t_root_tip, side);
    out_strand_seed = rv.tangent_seed.w;
    out_mat_idx = pc.material_idx;
    out_curr_clip = ubo.view_proj * vec4(world_pos, 1.0);
    out_prev_clip = ubo.prev_view_proj * vec4(prev_world_pos, 1.0);

    gl_Position = ubo.jittered_view_proj * vec4(world_pos, 1.0);
}
