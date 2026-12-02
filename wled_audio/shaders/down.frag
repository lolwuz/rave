#version 440
// Bloom chain: halve the picture with a small tent filter. Run five times (1/2 .. 1/32 of the
// scene); the final pass adds the levels back up, which gives a wide, smooth glow that the
// brightest pixels (LED cores, flashes) throw furthest.
#include "base.glsl"

layout(binding = 1) uniform sampler2D srcTex;

void main() {
    vec2 px = 1.0 / vec2(textureSize(srcTex, 0));
    vec2 uv = fbUV(vUV);
    vec3 c = texture(srcTex, uv).rgb * 4.0;
    c += texture(srcTex, uv + vec2(-1.0, -1.0) * px).rgb;
    c += texture(srcTex, uv + vec2(1.0, -1.0) * px).rgb;
    c += texture(srcTex, uv + vec2(-1.0, 1.0) * px).rgb;
    c += texture(srcTex, uv + vec2(1.0, 1.0) * px).rgb;
    fragColor = vec4(min(c / 8.0, vec3(64.0)), 1.0);
}
