#version 460

layout(location = 0) in vec3 in_pos;
layout(location = 1) in uint in_normal_oct;
layout(location = 2) in uint in_tangent_oct;
layout(location = 3) in uint in_uv_packed;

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
    vec4 albedo;
    vec4 pbr_wind;
    vec4 cull_params;
    vec4 local_sphere;
    uint index_offset;
    uint index_count;
    int vertex_offset;
    uint tex_slot;
};

layout(push_constant) uniform FoliageShadowPC {
    mat4 light_vp;
    float time_sec;
    float pad0;
    float pad1;
    float pad2;
} pc;

layout(std430, set = 0, binding = 0) readonly buffer FoliageInstanceBuffer {
    GpuFoliageInstance instances[];
};

layout(std430, set = 0, binding = 1) readonly buffer FoliageLayerBuffer {
    GpuFoliageLayer layers[];
};

layout(std430, set = 0, binding = 2) readonly buffer ShadowVisibleBuffer {
    uint shadow_visible_instances[];
};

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
    uint inst_idx = shadow_visible_instances[gl_InstanceIndex];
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
    vec3 world_pos = base_world + wind_curr;
    gl_Position = pc.light_vp * vec4(world_pos, 1.0);
}
