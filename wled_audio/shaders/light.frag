#version 440
// Light pass: the soft, glowing part of each look at reduced resolution, with feedback
// (the previous light buffer) for haze, trails and the liquid warp.
#include "common.glsl"
#include "arena.glsl"
#include "prism.glsl"
#include "depth.glsl"
#include "live.glsl"
#include "flow.glsl"
#include "panels.glsl"
#include "skyline.glsl"
#include "hive.glsl"

void main() {
    int look = int(cfg.x + 0.5);
    vec3 c;
    if (look == 0) c = rigLight(vUV);
    else if (look == 1) c = panelRoom(vUV, false);
    else if (look == 2) c = driveLight(vUV);
    else if (look == 3) c = fluidLight(vUV);
    else if (look == 4) c = silkCurtain(vUV, false);
    else if (look == 5) c = deckLight(vUV);
    else if (look == 6) c = cityScene(vUV, false);
    else if (look == 7) c = honeyLight(vUV);
    else if (look == 8) c = traceLight(vUV);
    else if (look == 9) c = pyroLight(vUV);
    else if (look == 10) c = arenaLight(vUV);
    else c = prismLight(vUV);
    fragColor = vec4(max(c, vec3(0.0)), 1.0);
}
