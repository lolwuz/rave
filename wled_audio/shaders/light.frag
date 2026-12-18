#version 440
// Light pass: the particles, surfaces and glowing parts of each look, with feedback
// (the previous light buffer) for recursive trails and material simulations.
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
    int look = int(cfg.x + 0.5);
    vec3 c;
    float relief = 1.;
    if (look == 0) c = mirageLight(vUV);
    else if (look == 1) c = panelRoom(vUV, false);
    else if (look == 2) c = undertowLight(vUV);
    else if (look == 3) c = marbleLight(vUV, relief);
    else if (look == 4) c = glitchField(vUV, false);
    else if (look == 5) c = moireLight(vUV);
    else if (look == 6) c = spectralScene(vUV, false);
    else if (look == 7) c = cultureLight(vUV);
    else if (look == 8) c = phaseLight(vUV);
    else if (look == 9) c = scatterLight(vUV);
    else if (look == 10) c = recursionLight(vUV, relief);
    else if (look == 11) c = kaleidoLight(vUV);
    else if (look == 12) c = afterLight(vUV);
    else if (look == 13) c = swarmLight(vUV);
    else if (look == 14) c = mercuryLight(vUV, relief);
    else if (look == 15) c = horizonLight(vUV);
    else c = bassLight(vUV);
    fragColor = vec4(max(c, vec3(0.0)), relief);
}
