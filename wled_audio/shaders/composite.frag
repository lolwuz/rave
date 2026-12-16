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

void main() {
    vec2 uv = vUV;
    int look = int(cfg.x + 0.5);
    vec3 base = texture(prevTex, fbUV(uv)).rgb;
    vec3 c;
    if (look == 0) c = rigSharp(uv, base);
    else if (look == 1) c = panelRoom(uv, true) + base * 0.23;
    else if (look == 2) c = driveSharp(uv, base);
    else if (look == 3) c = fluidSharp(uv, base);
    else if (look == 4) c = silkCurtain(uv, true) + base;
    else if (look == 5) c = deckSharp(uv, base);
    else if (look == 6) c = cityScene(uv, true) + base;
    else if (look == 7) c = honeySharp(uv, base);
    else if (look == 8) c = traceSharp(uv, base);
    else if (look == 9) c = pyroSharp(uv, base);
    else if (look == 10) c = base + arenaSharp(uv);
    else c = base + prismSharp(uv);
    if ((look == 0 || look == 10 || look == 11) && uv.y > 0.24) c += dust(uv, base);
    c += vec3(1.0, 0.86, 0.66) * show.x * show.x * 0.045;  // blinder: the whole room lights up a bit
    // Let the new rig open from the centre. Both looks are live and the
    // blend is in linear light, before bloom, the title and tone mapping.
    float iris = 0.38 * length((uv - 0.5) * vec2(1.0, 0.8));
    float weight = smoothstep(iris, iris + 0.76, fx.y);
    fragColor = vec4(max(c, vec3(0.0)), fx.y >= 1.0 ? 1.0 : weight);
}
