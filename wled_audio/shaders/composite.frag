#version 440
// Composite pass at full resolution: the light buffer + the crisp parts of each look, as linear
// HDR light. down.frag builds the bloom chain from it and final.frag puts it on the screen.
#include "common.glsl"

vec3 stageSharp(vec2 uv) {
    float n = nLeds();
    float cellPx = max(res.x / n, 1.0);
    float i = floor(uv.x * n);
    float lx = fract(uv.x * n) - 0.5;
    float ly = (uv.y - Y0) * res.y / cellPx;
    vec3 c = led((i + 0.5) / n);
    float d = length(vec2(lx, ly));
    float aa = 1.2 / cellPx;
    float core = 1.0 - smoothstep(0.26 - aa, 0.26 + aa, d);
    vec3 col = c * (core * 2.6 + exp(-d * d * 7.0) * 0.5) + vec3(luma(c)) * core * 1.8;
    col += vec3(0.012) * core;                            // unlit LEDs still show as dark dots
    if (uv.y < Y0) {                                      // wet floor: streaky reflections of the LEDs
        float dy = Y0 - uv.y;
        float wob = 0.75 + 0.25 * sin(dy * 110.0 + tm.x * 2.3 + i);
        col += c * exp(-lx * lx * 14.0) * exp(-dy * 10.0) * 0.45 * wob;
    }
    return col;
}

vec3 wallSharp(vec2 uv) {
    float cols = wallCols();
    float rows = cols / aspect();
    vec2 g = vec2(uv.x * cols, (uv.y - 0.5) * rows);
    vec2 cell = floor(g) + 0.5;
    vec2 l = fract(g) - 0.5;
    vec3 c = wallAt(cell.x / cols, abs(cell.y), rows);
    float cellPx = max(res.x / cols, 1.0);
    float aa = 1.2 / cellPx;
    vec2 q = abs(l) - vec2(0.27);
    float d = length(max(q, vec2(0.0))) - 0.12;
    float mask = 1.0 - smoothstep(-aa, aa, d);
    float inner = exp(-dot(l, l) * 9.0);
    return c * mask * (1.1 + 1.6 * inner) + vec3(0.004) * mask;
}

vec3 curtainSharp(vec2 uv) {
    float cols = curtainCols();
    float rows = cols / aspect();
    vec2 g = vec2(uv.x * cols, (1.0 - uv.y) * rows);
    vec2 cell = floor(g) + 0.5;
    vec2 l = fract(g) - 0.5;
    vec3 c = curtainAt(cell.x / cols, cell.y, rows);
    float aa = 1.2 / max(res.x / cols, 1.0);
    float mask = 1.0 - smoothstep(0.33 - aa, 0.33 + aa, length(l));          // round LEDs
    return c * mask * (1.1 + 1.8 * exp(-dot(l, l) * 14.0)) + vec3(0.004) * mask;
}

vec3 floorSharp(vec2 uv) {
    return uv.y < HZ ? floorAt(uv, true) : floorSky(uv) * 0.6;
}

vec3 eqSharp(vec2 uv) {
    float cols = eqCols();
    float rows = cols / aspect();
    float rowsUp = (1.0 - EQ0) * rows;
    vec2 g = vec2(uv.x * cols, abs(uv.y - EQ0) * rows);
    vec2 cell = floor(g) + 0.5;
    vec2 l = fract(g) - 0.5;
    vec3 c = eqAt(cell.x / cols, floor(g.y), rowsUp);
    float aa = 1.2 / max(res.x / cols, 1.0);
    float mask = squareMask(l, aa);
    vec3 lit = c * mask * (1.1 + 1.4 * exp(-dot(l, l) * 9.0)) + vec3(0.005) * mask * step(g.y, rowsUp);
    if (uv.y < EQ0) lit *= 0.22 * exp(-g.y * 0.35) * (0.8 + 0.2 * sin(g.y * 9.0 + tm.x * 2.0));   // floor reflection
    return lit;
}

vec3 hiveSharp(vec2 uv) {
    return hiveAt(uv, true);
}

void main() {
    vec2 uv = vUV;
    int look = int(cfg.x + 0.5);
    vec3 base = texture(prevTex, fbUV(uv)).rgb;
    vec3 c;
    if (look == 0) c = base + stageSharp(uv);
    else if (look == 1) c = wallSharp(uv) + base * 0.18;
    else if (look == 2) c = tunnel(uv, 1.0 / res.y) * 0.8 + base * 0.3;
    else if (look == 3) c = base + liquidRing(uv, 0.0028) * 1.3;
    else if (look == 4) c = curtainSharp(uv) + base * 0.18;
    else if (look == 5) c = floorSharp(uv) + base * 0.22;
    else if (look == 6) c = eqSharp(uv) + base * 0.18;
    else if (look == 7) c = hiveSharp(uv) + base * 0.18;
    else if (look == 8) c = base + scopeLines(uv, 0.0022) * 1.6;
    else c = base * 1.25;
    c += vec3(1.0, 0.86, 0.66) * show.x * show.x * 0.045;  // blinder: the whole room lights up a bit
    fragColor = vec4(max(c, vec3(0.0)), 1.0);             // linear light; the final pass blooms and tone-maps
}
