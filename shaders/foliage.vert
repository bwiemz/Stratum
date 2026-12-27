#version 460

layout(location = 0) in vec3 in_pos;
layout(location = 1) in uint in_normal_oct;
layout(location = 2) in uint in_tangent_oct;
layout(location = 3) in uint in_uv_packed;

layout(location = 0) out vec3 out_world_pos;
layout(location = 1) out vec3 out_world_normal;
layout(location = 2) out vec2 out_uv;
layout(location = 3) out vec4 out_instance_tint;
layout(location = 4) flat out uint out_layer_idx;
layout(location = 5) out vec4 out_curr_clip;
layout(location = 6) out vec4 out_prev_clip;
layout(location = 7) out float out_height_factor;

struct GpuFoliageInstance {
    vec4 row0;
    vec4 row1;
    vec4 row2;
    uint layer_idx;
    uint color_rgba8;
    float wind_phase;
    float cull_radius;
};

struct GpuFoliageLayer {
    vec4 albedo;       // rgb + alpha
    vec4 pbr_wind;     // x=roughness, y=metallic, z=wind_strength, w=wind_frequency
    vec4 cull_params;  // x=cull_dist_sq, y=alpha_cutoff, z=double_sided, w=cast_shadows
    vec4 local_sphere; // xyz=local center, w=local radius
    uint index_offset;
    uint index_count;
    int vertex_offset;
    uint tex_slot;
};

layout(push_constant) uniform FoliageDrawPC {
    float time_sec;
    float prev_time_sec;
    float pad0;
    float pad1;
} pc;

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

layout(std430, set = 2, binding = 0) readonly buffer FoliageInstanceBuffer {
    GpuFoliageInstance instances[];
};

layout(std430, set = 2, binding = 1) readonly buffer FoliageLayerBuffer {
    GpuFoliageLayer layers[];
};

layout(std430, set = 2, binding = 2) readonly buffer FoliageVisibleBuffer {
    uint visible_instances[];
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

// Organic wind vertex sway: root vertices at local_y <= 0.0 are strictly pinned to terrain!
vec3 eval_wind_offset(float local_y, vec3 inst_origin, float phase,
                      float strength, float freq, float t) {
    if (local_y <= 0.0 || strength <= 1e-5) {
        return vec3(0.0);
    }
    float h = local_y;
    float bend = h * (0.65 + 0.35 * min(h, 2.0));
    float world_wave = inst_origin.x * 0.23 + inst_origin.z * 0.19 + phase;
    float w1 = sin(t * freq * 2.1 + world_wave);
    float w2 = cos(t * freq * 3.7 + world_wave * 1.43 + h * 1.2) * 0.35;
    float gust = 0.78 + 0.22 * sin(t * freq * 0.8 + inst_origin.x * 0.07 - inst_origin.z * 0.09);
    vec2 wind_dir = normalize(vec2(0.86, 0.51));
    vec2 perp_dir = vec2(-wind_dir.y, wind_dir.x);
    vec2 horiz = (wind_dir * (w1 * gust) + perp_dir * w2) * (strength * bend);
    float droop = -min(dot(horiz, horiz) * 0.18, h * 0.25);
    return vec3(horiz.x, droop, horiz.y);
}

void main() {
    uint inst_idx = visible_instances[gl_InstanceIndex];
    GpuFoliageInstance inst = instances[inst_idx];
    GpuFoliageLayer layer = layers[inst.layer_idx];

    vec3 base_world = vec3(
        dot(inst.row0.xyz, in_pos) + inst.row0.w,
        dot(inst.row1.xyz, in_pos) + inst.row1.w,
        dot(inst.row2.xyz, in_pos) + inst.row2.w
    );
    vec3 inst_origin = vec3(inst.row0.w, inst.row1.w, inst.row2.w);

    vec3 wind_curr = eval_wind_offset(in_pos.y, inst_origin, inst.wind_phase,
                                      layer.pbr_wind.z, layer.pbr_wind.w, pc.time_sec);
    vec3 wind_prev = eval_wind_offset(in_pos.y, inst_origin, inst.wind_phase,
                                      layer.pbr_wind.z, layer.pbr_wind.w, pc.prev_time_sec);

    vec3 world_pos = base_world + wind_curr;
    vec3 prev_world_pos = base_world + wind_prev;

    mat3 model3 = mat3(
        vec3(inst.row0.x, inst.row1.x, inst.row2.x),
        vec3(inst.row0.y, inst.row1.y, inst.row2.y),
        vec3(inst.row0.z, inst.row1.z, inst.row2.z)
    );
    mat3 normal_mat = transpose(inverse(model3));
    vec3 local_n = decode_oct_snorm16x2(in_normal_oct);
    vec3 wn = normalize(normal_mat * local_n + vec3(wind_curr.x, 0.0, wind_curr.z) * 0.25);

    out_world_pos = world_pos;
    out_world_normal = wn;
    out_uv = unpackHalf2x16(in_uv_packed);
    out_instance_tint = unpackUnorm4x8(inst.color_rgba8);
    out_layer_idx = inst.layer_idx;
    out_curr_clip = ubo.view_proj * vec4(world_pos, 1.0);
    out_prev_clip = ubo.prev_view_proj * vec4(prev_world_pos, 1.0);
    float max_h = max(layer.local_sphere.w * 2.0, 0.5);
    out_height_factor = clamp(max(in_pos.y, 0.0) / max_h, 0.0, 1.0);

    mat4 vp = ((ubo.nextgen_flags & 64u) != 0u) ? ubo.jittered_view_proj : ubo.view_proj;
    gl_Position = vp * vec4(world_pos, 1.0);
}
