#version 460

layout(location = 0) in vec2 in_uv;
layout(location = 1) in vec4 in_color;
layout(location = 2) flat in uint in_flags;

layout(set = 0, binding = 0) uniform sampler2D ui_tex;

layout(location = 0) out vec4 out_color;

void main() {
    if (in_flags == 0u) {
        out_color = in_color;
    } else if (in_flags == 1u) {
        out_color = in_color * texture(ui_tex, in_uv);
    } else {
        // Screen-space derivative anti-aliased SDF glyph rendering
        float dist = texture(ui_tex, in_uv).r;
        float width = max(fwidth(dist), 0.02);
        float alpha = smoothstep(0.5 - width, 0.5 + width, dist);
        out_color = vec4(in_color.rgb, in_color.a * alpha);
    }
}
