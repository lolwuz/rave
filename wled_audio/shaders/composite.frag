#version 440
// Composite pass at full resolution: the light buffer + the crisp parts of each look, as linear
// HDR light. down.frag builds the bloom chain from it and final.frag puts it on the screen.
#include "common.glsl"
#include "arena.glsl"
#include "prism.glsl"
#include "depth.glsl"
#include "live.glsl"
#include "flow.glsl"
#include "panels.glsl"
#include "skyline.glsl"
#include "hive.glsl"
#include "afterimage.glsl"
#include "galaxy.glsl"
#include "ferrofluid.glsl"
#include "horizon.glsl"
#include "bass.glsl"

void main() {
    vec2 uv = vUV;
    int look = int(cfg.x + 0.5);
    vec4 light = texture(prevTex, fbUV(uv));
    vec3 base = light.rgb;
    vec3 c;
    if (look == 0) c = mirageSharp(uv, base);
    else if (look == 1) c = panelRoom(uv, true) + base * 0.23;
    else if (look == 2) c = undertowSharp(uv, base);
    else if (look == 3) c = marbleSharp(uv, base);
    else if (look == 4) c = glitchField(uv, true) + base * .33;
    else if (look == 5) c = moireSharp(uv, base);
    else if (look == 6) c = spectralScene(uv, true) + base;
    else if (look == 7) c = cultureSharp(uv, base);
    else if (look == 8) c = phaseSharp(uv, base);
    else if (look == 9) c = scatterSharp(uv, base);
    else if (look == 10) c = recursionSharp(uv, light);
    else if (look == 11) c = kaleidoSharp(uv, base);
    else if (look == 12) c = afterSharp(uv, base);
    else if (look == 13) c = swarmSharp(uv, base);
    else if (look == 14) c = mercurySharp(uv, base);
    else if (look == 15) c = horizonSharp(uv, base);
    else c = bassSharp(uv, base);
    if (look == 1) c += vec3(1.0, 0.86, 0.66) * show.x * show.x * 0.045;
    // Keep dark gaps between strands as layers overlap in the feedback.
    // Apply this before the dissolve so the wall keeps its own transfer.
    else c *= smoothstep(vec3(.0), vec3(.12), c) * .63 + .37;
    // Let bright folds of the incoming image bleed through ahead of the
    // shadows. Both looks continue to evolve throughout a dissolve.
    float weight = 1.;
    if (fx.y < 1.) {
        float ink = fbm(plane(uv) * 3. + fx.z * 31. + drift.y * .05);
        float start = .46 * clamp(ink - .23 * smoothstep(.01, .46, luma(c)), 0., 1.);
        weight = smoothstep(start, start + .54, fx.y);
    }
    fragColor = vec4(max(c, vec3(0.0)), fx.y >= 1.0 ? 1.0 : weight);
}
