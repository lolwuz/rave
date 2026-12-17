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
layout(binding = 9) uniform sampler2D mapTex;   // static song timeline, premultiplied sRGB

vec3 finish(vec3 c, vec2 uv, float surroundLight) {
    vec2 v = (uv - 0.5) * vec2(1.0, 1.15);
    c *= 1.0 - (0.5 + 0.25 * song.z) * smoothstep(0.3, 0.9, length(v));   // the build-up closes in
    float m = max(max(c.r, c.g), c.b);
    if (cfg.y > 1.5) {
        // HDR10+ Gaming uses source-side tone mapping. Preserve hue and
        // SDR white. Give isolated sparks more headroom than broad washes.
        float room = max(.001, cfg.w - 1.);
        room *= 1. - .32 * smoothstep(.18, 1.6, surroundLight);
        if (m > 1.) c *= (1. + room * (1. - exp(-(m - 1.) / room))) / m;
        return c * cfg.z;
    }
    if (cfg.y > 0.5) {
        // HDR: 1.0 = SDR white; very hot light turns white and rolls off softly towards the peak
        c += vec3(max(m - 2.0, 0.0) * 0.10);
        m = max(max(c.r, c.g), c.b);
        float pk = max(cfg.w, 1.25);
        if (m > 1.0) c *= (1.0 + (pk - 1.0) * (1.0 - exp(-(m - 1.0) / (pk - 1.0)))) / m;
        return c * cfg.z;
    }
    // Roll a fixture's channels off together to preserve the hue of
    // saturated light, letting only the hottest cores approach white.
    // Retain the wall's original lamp response.
    if (abs(cfg.x - 1.) > .5 && m > .72) {
        float exposed = .72 + .28 * (1. - exp(-3.57 * (m - .72)));
        c *= exposed / m;
        c = mix(c, vec3(exposed), .52 * smoothstep(1.2, 5.4, m));
    } else {
        c += vec3(max(m - 1.0, 0.0) * 0.2);
        vec3 k = vec3(0.72);
        c = mix(c, k + (1.0 - k) * (1.0 - exp(-(c - k) / (1.0 - k))), step(k, c));
    }
    c = clamp(c, 0.0, 1.0);
    c = mix(c * 12.92, 1.055 * pow(c, vec3(1.0 / 2.4)) - 0.055, step(vec3(0.0031308), c));   // sRGB
    c += (hash12(gl_FragCoord.xy + fract(tm.x * 7.13) * 91.0) - 0.5) / 255.0;   // dither: no banding
    return c;
}

void main() {
    vec2 uv = vUV;
    vec2 c0 = uv - 0.5;
    float A = aspect();
    // Close in as the rig winds up. A gentle lens pulse follows the bass drum,
    // with a quick release on the first beat of the chorus. Keep the game still.
    float b = song.z * song.z;
    float strength = rhythm.w * beat.w * (1.0 - wallfx3.w);
    float abstractScene = strength * step(.5, abs(cfg.x - 1.));
    float kick = rhythm.y * exp(-ages.x * 9.0 / max(fx2.w, 0.3));
    float push = lens.x * b + lens.y * kick * song.x + 0.021 * cue.x * lens.z;
    uv = 0.5 + c0 * (1.0 - push * strength);
    uv.x += fx.x * 0.22 * push * strength;
    // Pivot about the leading voice. Ease out to the edge of the frame
    // so the rotation never reveals a clamped strip along a screen edge.
    vec2 inset = max(vec2(0.), 1. - 4. * c0 * c0);
    vec2 arm = (c0 - vec2(.15 * fx.x, .13 * leadAt(.0))) * vec2(A, 1.);
    float bank = .106 * motif.z;
    vec2 move = bank * vec2(-arm.y, arm.x) / vec2(A, 1.);
    move -= c0 * (.077 * arrange.w + .029 * (1. - arrange.x));
    uv += move * inset * abstractScene;
    // drop: a shock ring runs out from the centre
    float age = ages.z;
    if (age < 1.2 && cue.w > 0.5 && lens.z > 0.0) {
        float r = length(c0 * vec2(A, 1.0));
        float w = r - age * 1.5;
        vec2 dir = c0 / max(length(c0), 1e-4);
        uv -= dir * sin(w * 38.0) * exp(-w * w * 55.0) * exp(-age * 3.0) * 0.022 * strength * lens.z;
    }
    uv = clamp(uv, vec2(0.001), vec2(0.999));
    vec2 f = fbUV(uv);
    vec3 scene = texture(sceneTex, f).rgb;
    vec3 local = texture(bloom0, f).rgb;
    vec3 nearby = texture(bloom1, f).rgb;
    vec3 nearGlow = local * .30 + nearby * .26;
    vec3 middle = texture(bloom2, f).rgb;
    vec3 wide = texture(bloom4, f).rgb;
    vec3 haze = middle * .20 + texture(bloom3, f).rgb * .14 + wide * .10;
    // Separate the broad halo from fine detail. A sparse line stays in
    // focus while bright distant highlights spread as the room opens.
    float air = .30 + .46 * arrange.x + .57 * motif.w;
    vec3 glow = nearGlow + haze * mix(1., air, abstractScene);
    float edgeLight = smoothstep(.015, .40, max(luma(local), luma(scene)));
    // At high DPI a 2-pixel filter barely reaches across a lit strand.
    // Reuse the next bloom level to restore contrast across its shoulders.
    // Limit the gain in linear light and scale RGB together, so bright HDR
    // edges can't cast dark outlines or false colours into neighbouring haze.
    float centre = luma(scene);
    float surround = luma(.30 * local + .46 * nearby + .24 * middle);
    float contrast = (centre - surround) / (.045 + centre + surround);
    float focus = detailScale() * (1. - wallfx3.w);
    scene *= 1. + focus * clamp(.82 * contrast, -.19, .23);
    scene = max(vec3(0.), scene + (scene - local) * (.23 * abstractScene * edgeLight));
    float motion = abstractScene * smoothstep(.39, 1.75, abs(travel.y));
    if (motion > .001) {
        // Stretch the luminous part along the direction of travel.
        vec2 delta = (f - .5) * .026 * travel.y;
        vec3 streak = texture(bloom1, f - delta).rgb * .7 + texture(bloom2, f - 2. * delta).rgb * .3;
        glow += motion * .37 * max(vec3(0.), streak - 1.5 * haze);
    }
    // more glow in the big parts of the song, a touch more on every kick
    float k = lens.w * (0.28 + 0.14 * song.x + 0.10 * kick + 0.17 * cue.x);
    vec3 c = scene * (1.0 - 0.35 * k) + glow * k;         // glow spreads the light; it doesn't lift the blacks much
    // The strips already dim before a mapped drop. Let the glow and history
    // recede too, keeping a trace of colour. No predicted blackout in live mode.
    c *= 1.0 - 0.82 * cue.y * strength;
    // Let stage light and bloom settle together, including trails from
    // earlier notes. Titles, the pad game and screen colours stay legible.
    c *= sqrt(keyCol.a);
    // song title, bottom left
    if (fx2.z > 0.003) {
        float h = min(0.114, A / 7.6);
        vec2 pos = (vUV * vec2(A, 1.0)) / h;
        float opacity = smoothstep(0.0, 1.0, fx2.z);
        float shade = (1.0 - smoothstep(0.6, 8.0, pos.x)) * (1.0 - smoothstep(1.0, 2.5, pos.y));
        c *= 1.0 - 0.88 * shade * opacity;
        vec2 t = vec2((pos.x - 0.79) / 6.4, pos.y - 0.52 + 0.16 * (1.0 - opacity));
        // A narrow light from the current palette marks the lower third.
        float x = abs(pos.x - 0.56);
        float line = 1.0 - smoothstep(0.015, 0.015 + 1.1 / (res.y * h), x);
        line *= 1.0 - smoothstep(0.38, 0.42, abs(t.y - 0.5));
        c += mix(accCol.rgb, vec3(1.0), 0.28) * line * opacity;
        if (t.x > 0.0 && t.x < 1.0 && t.y > 0.0 && t.y < 1.0) {
            vec4 tx = texture(titleTex, vec2(t.x, 1.0 - t.y));
            c = mix(c, vec3(0.92), tx.a * opacity);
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
    c = finish(c, vUV, luma(wide));
    // The map stays fixed while the diffuse colour behind it follows the camera.
    if (fillCol.a > 0.0) {
        float width = mix(.94, .84, smoothstep(980., 1700., res.x));
        vec2 dims = vec2(textureSize(mapTex, 0)) * .5;
        float h = clamp(width * A * dims.y / dims.x, min(40. / res.y, .10), .10);
        vec2 uvMap = vec2((vUV.x - .5) / width + .5, (.982 - vUV.y) / h);
        if (all(greaterThan(uvMap, vec2(0.0))) && all(lessThan(uvMap, vec2(1.0)))) {
            vec2 size = vec2(width, h) * res.xy;
            float scale = size.y / dims.y;
            float radius = 9. * scale;
            vec2 q = abs(uvMap - .5) * size - .5 * size + radius;
            float edge = length(max(q, vec2(0.))) + min(0., max(q.x, q.y)) - radius;
            float rim = smoothstep(-1. - .55 * scale, -.35, edge);
            // Reuse two blurred scene levels. Compress the tint to keep
            // small white labels readable even during full-screen flashes.
            vec3 tint = mix(middle, wide, .73) * sqrt(keyCol.a);
            tint /= .28 + max(tint.r, max(tint.g, tint.b));
            vec3 glass = vec3(.088, .10, .14) + .25 * tint + .068 * (1. - uvMap.y);
            glass += rim * mix(.32, .12, uvMap.y);
            vec4 m = texture(mapTex, uvMap);
            vec3 ink = glass * (1. - m.a) + m.rgb;
            if (accCol.a >= 0.0) {
                vec2 px = (uvMap - vec2(accCol.a, 28. / dims.y)) * size;
                float stem = length(vec2(px.x, max(0., abs(px.y) - 7. * scale)));
                float dist = min(length(px) - 4.2 * scale, stem - max(.9, 1.1 * scale));
                ink *= 0.25 + 0.75 * smoothstep(0.5, 0.5 + 2.0 * scale, dist);
                ink = mix(ink, vec3(1.0, 0.68, 0.22), 1.0 - smoothstep(-0.5, 0.5, dist));
            }
            if (cfg.y > 0.5) ink = pow(ink, vec3(2.2)) * cfg.z;
            c = mix(c, ink, (1. - smoothstep(-1., 0., edge)) * fillCol.a);
        }
    }
    fragColor = vec4(c, 1.0);
}
