#version 460

struct GpuHairRibbonVertex {
    vec4 curr_pos_width; // xyz = current world pos, w = half ribbon width
    vec4 prev_pos_t;     // xyz = prev-frame world pos, w = t in [0..1]
    vec4 tangent_seed;   // xyz = unit strand tangent, w = per-strand variation [0..1]
};

layout(std430, set = 0, binding = 0) readonly buffer HairRibbonBuffer {
    GpuHairRibbonVertex ribbon_verts[];
};

layout(push_constant) uniform HairShadowPC {
    mat4 light_vp;
    uint base_vertex_offset;
    uint points_per_strand;
    uint strand_count;
    uint pad0;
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

    uint pt_off = (corner == 2u || corner == 3u || corner == 5u) ? 1u : 0u;
    float side = (corner == 1u || corner == 4u || corner == 5u) ? 1.0 : -1.0;

    uint v_idx = pc.base_vertex_offset + strand_idx * pc.points_per_strand + seg_idx + pt_off;
    GpuHairRibbonVertex rv = ribbon_verts[v_idx];

    vec3 center = rv.curr_pos_width.xyz;
    // Slight width boost in shadow map so thin ribbons cast stable shadows without aliasing
    float half_w = rv.curr_pos_width.w * 1.25;
    vec3 T = safe_normalize(rv.tangent_seed.xyz, vec3(0.0, -1.0, 0.0));

    // Extract view/light forward axis from column-major light_vp row 2
    vec3 light_fwd = safe_normalize(vec3(pc.light_vp[0][2], pc.light_vp[1][2], pc.light_vp[2][2]),
                                    vec3(0.0, -1.0, 0.0));
    vec3 side_vec = cross(T, light_fwd);
    if (dot(side_vec, side_vec) <= 1e-8) {
        vec3 fallback_ref = (abs(T.y) < 0.9) ? vec3(0.0, 1.0, 0.0) : vec3(1.0, 0.0, 0.0);
        side_vec = cross(T, fallback_ref);
    }
    side_vec = safe_normalize(side_vec, vec3(1.0, 0.0, 0.0));

    vec3 world_pos = center + side_vec * (side * half_w);
    gl_Position = pc.light_vp * vec4(world_pos, 1.0);
}
