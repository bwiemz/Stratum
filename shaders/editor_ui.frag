#version 460

layout(location = 0) in vec2 in_uv;
layout(location = 1) in vec4 in_color;

layout(set = 0, binding = 0) uniform sampler2D font_atlas;
layout(set = 0, binding = 1) uniform sampler2D preview_tex;

layout(location = 0) out vec4 out_color;

void main() {
    if (in_uv.x >= 2.0) {
        vec4 texel = texture(preview_tex, vec2(in_uv.x - 2.0, in_uv.y));
        out_color = vec4(texel.rgb * in_color.rgb, texel.a * in_color.a);
    } else {
        float mask = (in_uv.x < 0.0) ? 1.0 : texture(font_atlas, in_uv).r;
        out_color = vec4(in_color.rgb, in_color.a * mask);
    }
}
