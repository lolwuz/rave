#version 440
// Final pass: the scene + bloom, the camera moves that follow the song (push-in during a
// build-up, a shock ring on the drop), the title overlay, then output as scRGB (HDR displays,
// highlights above SDR white) or tone-mapped, dithered sRGB.
#include "base.glsl"

layout(binding = 1) uniform sampler2D sceneTex;
layout(binding = 2) uniform sampler2D bloom0;   // 1/2
layout(binding = 3) uniform sampler2D bloom1;   // 1/4
layout(binding = 4) uniform sampler2D bloom2;   // 1/8
layout(binding = 5) uniform sampler2D bloom3;   // 1/16
layout(binding = 6) uniform sampler2D bloom4;   // 1/32
layout(binding = 7) uniform sampler2D titleTex; // song title, white on transparent
layout(binding = 8) uniform sampler2D gameTex;  // the pad game: the middle of the picture, 1.2 x its height wide

vec3 finish(vec3 c, vec2 uv) {
    vec2 v = (uv - 0.5) * vec2(1.0, 1.15);
    c *= 1.0 - (0.5 + 0.25 * song.z) * smoothstep(0.3, 0.9, length(v));   // the build-up closes in
    float m = max(max(c.r, c.g), c.b);
    if (cfg.y > 0.5) {
        // HDR: 1.0 = SDR white; very hot light turns white and rolls off softly towards the peak
        c += vec3(max(m - 2.0, 0.0) * 0.10);
        m = max(max(c.r, c.g), c.b);
        float pk = max(cfg.w, 1.25);
        if (m > 1.0) c *= (1.0 + (pk - 1.0) * (1.0 - exp(-(m - 1.0) / (pk - 1.0)))) / m;
        return c * cfg.z;
    }
    // SDR: overexposed light burns towards white, then a soft shoulder
    c += vec3(max(m - 1.0, 0.0) * 0.2);
    vec3 k = vec3(0.72);
    c = mix(c, k + (1.0 - k) * (1.0 - exp(-(c - k) / (1.0 - k))), step(k, c));
    c = clamp(c, 0.0, 1.0);
    c = mix(c * 12.92, 1.055 * pow(c, vec3(1.0 / 2.4)) - 0.055, step(vec3(0.0031308), c));   // sRGB
    c += (hash12(gl_FragCoord.xy + fract(tm.x * 7.13) * 91.0) - 0.5) / 255.0;   // dither: no banding
    return c;
}

void main() {
    vec2 uv = vUV;
    vec2 c0 = uv - 0.5;
    float A = aspect();
    // build-up: the camera pushes in and starts to tremble
    float b = song.z * song.z;
    uv = 0.5 + c0 * (1.0 - 0.07 * b);
    uv += 0.0016 * b * vec2(sin(tm.x * 31.0), cos(tm.x * 37.0));
    // drop: a shock ring runs out from the centre
    float age = ages.z;
    if (age < 1.2) {
        float r = length(c0 * vec2(A, 1.0));
        float w = r - age * 1.5;
        vec2 dir = c0 / max(length(c0), 1e-4);
        uv -= dir * sin(w * 38.0) * exp(-w * w * 55.0) * exp(-age * 3.0) * 0.022;
    }
    uv = clamp(uv, vec2(0.001), vec2(0.999));
    vec2 f = fbUV(uv);
    vec3 scene = texture(sceneTex, f).rgb;
    vec3 glow = texture(bloom0, f).rgb * 0.30 + texture(bloom1, f).rgb * 0.26 + texture(bloom2, f).rgb * 0.20
              + texture(bloom3, f).rgb * 0.14 + texture(bloom4, f).rgb * 0.10;
    // more glow in the big parts of the song, a touch more on every kick
    float k = 0.26 + 0.14 * song.x + 0.08 * exp(-ages.x * 7.0 / max(fx2.w, 0.3));
    vec3 c = scene * (1.0 - 0.35 * k) + glow * k;         // glow spreads the light; it doesn't lift the blacks much
    c *= fx.y;                                            // switching looks dips through black
    // song title, bottom left
    if (fx2.z > 0.003) {
        float h = 0.12;                                   // height of the title box (screen heights)
        vec2 t = vec2((vUV.x * A - 0.045) / (h * 6.4), (vUV.y - 0.06) / h);
        if (t.x > 0.0 && t.x < 1.0 && t.y > 0.0 && t.y < 1.0) {
            vec4 tx = texture(titleTex, vec2(t.x, 1.0 - t.y));
            c = mix(c * (1.0 - 0.6 * tx.a * fx2.z), vec3(0.85), tx.r * tx.a * fx2.z);
        }
    }
    // the pad game plays in front of the wall, and the wall plays along
    if (wallfx3.w > 0.003) {
        float w = wallfx3.w;
        float gs = min(1.0, A / 1.2);                      // a narrow window: all of it, smaller
        vec2 g = vec2((vUV.x - 0.5) * A / 1.2, 0.5 - vUV.y) / gs + 0.5;
        c *= 1.0 - 0.25 * w;                               // the wall steps back a little
        // a hit lights the wall around its pad: the wall's own tiles flare, the light runs outwards
        vec2 hp = vec2(0.0, 872.0 / 1080.0);
        float lit = 0.0;
        for (int i = 0; i < 2; i++) {
            vec4 hit = i == 0 ? gamefx : gamefx2;
            if (hit.x < 0.8 && hit.z > 0.0) {
                vec2 d = (g - vec2(hit.y, hp.y)) * vec2(1.2, 1.0);
                float r = 0.10 + hit.x * 1.3;
                lit += hit.z * exp(-hit.x * 5.5) * exp(-dot(d, d) / (r * r));
            }
        }
        c *= 1.0 + 2.4 * lit * w;
        c *= 1.0 + 0.45 * gamefx.w * w * exp(-tm.z * 4.0);  // show time: the whole wall beats with the song
        if (g.x > 0.0 && g.x < 1.0 && g.y > 0.0 && g.y < 1.0) {
            vec4 gx = texture(gameTex, g);                // premultiplied sRGB
            vec3 lin = pow(gx.rgb / max(gx.a, 1e-4), vec3(2.2)) * gx.a * w;
            // under the lanes the wall is only a dim glow, however bright it plays
            vec3 dim = c * 0.35;
            dim /= 1.0 + 3.0 * luma(dim);
            c = mix(c, dim, min(1.0, gx.a * 1.5) * w);
            gx.a *= w;
            c = c * (1.0 - gx.a) + lin * (cfg.y > 0.5 ? 1.25 : 1.0);
        }
    }
    fragColor = vec4(finish(c, vUV), 1.0);
}
