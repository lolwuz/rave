#version 440
// Light pass: the soft, glowing part of each look at reduced resolution, with feedback
// (the previous light buffer) for haze, trails and the liquid warp.
#include "common.glsl"

vec3 stageLight(vec2 uv) {
    float A = aspect();
    vec2 p = vec2(uv.x * A, uv.y);
    float t = tm.x;
    float energy = 0.45 + 0.55 * show.y;
    float haze = fbm(vec2(p.x * 2.0 + t * 0.03, p.y * 2.4 - t * 0.11));
    haze = 0.3 + 1.25 * haze * haze;
    haze *= 1.0 + 0.3 * fx.x * (uv.x - 0.5) * 2.0;                 // brighter on the side the sound is on
    haze *= 1.0 + 0.25 * hatEnv() * vnoise(p * 60.0 + t * 3.0);    // hi-hats glitter in the haze
    vec3 col = vec3(0.0);
    if (uv.y >= Y0) {
        const int NB = 16;
        float sway = 0.22 + 0.12 * show.y;
        float fan = 0.75 * sin(t * 0.09);
        float bp = sin(tm.z * 2.0 * PI) * 0.05 * energy;
        float spread = 0.07 + 0.05 * kickEnv() * energy + 0.03 * snareEnv();
        // small parts of the song run half the rig; the big ones (and the last chorus) all of it
        float rig = smoothstep(0.35, 0.75, level() + 0.25 * song.y);
        for (int i = 0; i < NB; i++) {
            float fi = (float(i) + 0.5) / float(NB);
            vec3 c = ledSoft(fi, 0.5 / float(NB));
            if (i % 2 == 1) c *= rig;
            if (luma(c) < 0.0005) continue;
            float side = (i % 2 == 0) ? 1.0 : -1.0;
            // the beams lean the way the light on the strip is moving (scanners, moving heads)
            float lean = (fi < 0.5 ? fx2.x : fx2.y) * 0.55;
            float ang = sin(t * 0.33 + float(i) * 0.83 + fx.z * 40.0) * sway * (1.0 - 0.5 * abs(lean))
                      + (fi - 0.5) * fan + bp * side + lean;
            vec2 dir = vec2(sin(ang), cos(ang));
            vec2 v = p - vec2(fi * A, Y0);
            float along = dot(v, dir);
            if (along <= 0.0) continue;
            float perp = v.x * dir.y - v.y * dir.x;
            float w = 0.005 + along * spread;
            float fall = exp(-along * 0.5) / (1.0 + along * 1.2);
            col += c * exp(-perp * perp / (w * w)) * fall;
        }
        // the top strip (truss) shines down
        if (show.w > 0.5) {
            for (int i = 0; i < 8; i++) {
                float fi = (float(i) + 0.5) / 8.0;
                vec3 c = ledTop(fi);
                float ang = PI + sin(t * 0.29 + float(i) * 1.3) * 0.3;
                vec2 dir = vec2(sin(ang), cos(ang));
                vec2 v = p - vec2(fi * A, 1.0);
                float along = dot(v, dir);
                if (along <= 0.0) continue;
                float perp = v.x * dir.y - v.y * dir.x;
                float w = 0.006 + along * 0.08;
                col += c * exp(-perp * perp / (w * w)) * exp(-along * 0.7) * 0.6;
            }
        }
        col *= haze * (1.0 + 1.3 * kickEnv() * energy + 0.6 * dropEnv());
        float dy = uv.y - Y0;
        col += ledSoft(uv.x, 0.025) * (exp(-dy * 30.0) * 0.8 + exp(-dy * 5.0) * 0.18 * haze);
    } else {
        // floor: a pool of light under the strip and a rippled reflection of the stage
        float dy = Y0 - uv.y;
        col += ledSoft(uv.x, 0.04) * exp(-dy * 16.0) * 0.45;
        vec2 m = vec2(uv.x + 0.003 * sin(uv.y * 140.0 + t * 1.7) * (1.0 + dy * 6.0), 2.0 * Y0 - uv.y);
        col += texture(prevTex, fbUV(m)).rgb * 0.30 * exp(-dy * 4.0);
    }
    // faint backdrop in the show's palette so the stage is never pitch black
    col += mix(fillCol.rgb, keyCol.rgb, fbm(vec2(uv.x * 1.5 + t * 0.02, t * 0.03)))
         * 0.008 * (0.4 + show.y) * smoothstep(Y0, 1.0, uv.y);
    // blinder: the haze lights up warm white
    col += vec3(1.0, 0.86, 0.66) * show.x * show.x * 0.35 * haze;
    if (uv.y >= Y0) {
        // smoke lingers and drifts upwards
        vec2 q = uv - vec2(0.002 * sin(uv.y * 8.0 + t * 0.7), 0.04 * tm.y);
        vec3 prev = texture(prevTex, fbUV(q)).rgb;
        col = mix(col, prev, exp(-tm.y / 0.10) * 0.75);
    }
    return col;
}

vec3 wallLight(vec2 uv) {
    float cols = wallCols();
    float rows = cols / aspect();
    vec2 g = vec2(uv.x * cols, (uv.y - 0.5) * rows);
    return wallAt(uv.x, abs(g.y), rows) * 0.9;
}

vec3 tunnelLight(vec2 uv) {
    vec3 c = tunnel(uv, 1.0 / res.w);
    // light streaks: the previous frame, pulled slightly towards the centre
    vec2 ctr = tunnelCentre();
    vec2 p = vec2(uv.x * aspect(), uv.y) - ctr;
    vec2 q = ctr + p * (1.0 - 0.9 * tm.y);
    vec3 prev = texture(prevTex, fbUV(vec2(q.x / aspect(), q.y))).rgb;
    return max(c, prev * exp(-tm.y / 0.07));
}

vec3 liquidLight(vec2 uv) {
    float A = aspect();
    float t = tm.x;
    float f = clamp(tm.y * 60.0, 0.0, 4.0);               // frames at 60 fps (keeps it fps-independent)
    vec2 p = vec2((uv.x - 0.5) * A, uv.y - 0.5);
    float r = length(p);
    float zoom = 1.0 + (0.006 + 0.016 * audio.x + 0.035 * kickEnv()) * f;
    float turn = fx.z < 0.5 ? 1.0 : -1.0;
    float rot = turn * (0.003 * sin(t * 0.21) + 0.005 * (audio.y - 0.25) + 0.002 * level()) * f;
    vec2 q = p / zoom;
    float folds = floor(fract(fx.z * 5.0) * 3.0);          // 0 = free, 1 = mirrored, 2 = four-fold
    if (folds > 0.5) q.x = abs(q.x);
    if (folds > 1.5) q.y = abs(q.y);
    q = mat2(cos(rot), -sin(rot), sin(rot), cos(rot)) * q;
    float kx = 5.0 + 4.0 * fx.w;                           // the ripple changes with every part
    q += 0.0025 * f * (0.4 + audio.z) * vec2(sin(p.y * (kx + 2.0) + t * 1.1), cos(p.x * kx - t * 0.9));
    vec2 quv = vec2(q.x / A + 0.5, q.y + 0.5);
    vec2 px = 1.0 / res.zw;
    vec3 prev = texture(prevTex, fbUV(quv)).rgb * 0.5
              + (texture(prevTex, fbUV(quv + vec2(px.x, 0.0))).rgb + texture(prevTex, fbUV(quv - vec2(px.x, 0.0))).rgb
               + texture(prevTex, fbUV(quv + vec2(0.0, px.y))).rgb + texture(prevTex, fbUV(quv - vec2(0.0, px.y))).rgb) * 0.125;
    vec3 c = prev * pow(0.955, f);
    c += liquidRing(uv, 0.006) * 0.45 * f;
    c += avg.rgb * exp(-r * r * 40.0) * kickEnv() * 0.12 * f;
    c += vec3(1.0, 0.86, 0.66) * show.x * show.x * exp(-r * r * 6.0) * 0.1 * f;
    return min(c, vec3(8.0));
}

vec3 curtainLight(vec2 uv) {
    float cols = curtainCols();
    float rows = cols / aspect();
    return curtainAt(uv.x, (1.0 - uv.y) * rows, rows) * 0.9;
}

vec3 floorLight(vec2 uv) {
    return uv.y < HZ ? floorAt(uv, false) * 0.8 : floorSky(uv);
}

vec3 eqLight(vec2 uv) {
    float cols = eqCols();
    float rows = cols / aspect();
    float rowsUp = (1.0 - EQ0) * rows;
    float yy = abs(uv.y - EQ0) * rows;
    vec3 c = eqAt((floor(uv.x * cols) + 0.5) / cols, yy, rowsUp);
    return uv.y >= EQ0 ? c * 0.8 : c * 0.25 * exp(-yy * 0.35);
}

vec3 hiveLight(vec2 uv) {
    return hiveAt(uv, false) * 0.85;
}

vec3 scopeLight(vec2 uv) {
    // echoes of the line drift away from it, up and down, and fade
    float f = clamp(tm.y * 60.0, 0.0, 4.0);
    float mid = show.w > 0.5 ? 0.51 : 0.5;
    vec2 q = vec2(0.5 + (uv.x - 0.5) / (1.0 + 0.004 * f), mid + (uv.y - mid) / (1.0 + (0.022 + 0.03 * kickEnv()) * f));
    vec3 prev = texture(prevTex, fbUV(q)).rgb * pow(0.90 + 0.05 * level(), f);
    vec3 c = scopeLines(uv, 0.007) * 0.55 * f;
    c += avg.rgb * exp(-abs(uv.y - mid) * 9.0) * 0.03 * (1.0 + 2.0 * kickEnv());
    return min(max(prev, c) + c * 0.3, vec3(8.0));
}

vec3 burstLight(vec2 uv) {
    float f = clamp(tm.y * 60.0, 0.0, 4.0);
    // trails: the last frame, sinking a little
    vec3 prev = texture(prevTex, fbUV(uv + vec2(0.0, 0.0018 * f))).rgb * pow(0.86, f);
    vec3 c = bursts(uv);
    // the strip glows along the bottom so the stage is never empty
    c += ledSoft(uv.x, 0.03) * (exp(-uv.y * 22.0) * 0.7 + exp(-uv.y * 4.0) * 0.06 * (1.0 + 1.5 * kickEnv()));
    return min(max(prev, c), vec3(8.0));
}

void main() {
    int look = int(cfg.x + 0.5);
    vec3 c;
    if (look == 0) c = stageLight(vUV);
    else if (look == 1) c = wallLight(vUV);
    else if (look == 2) c = tunnelLight(vUV);
    else if (look == 3) c = liquidLight(vUV);
    else if (look == 4) c = curtainLight(vUV);
    else if (look == 5) c = floorLight(vUV);
    else if (look == 6) c = eqLight(vUV);
    else if (look == 7) c = hiveLight(vUV);
    else if (look == 8) c = scopeLight(vUV);
    else c = burstLight(vUV);
    fragColor = vec4(max(c, vec3(0.0)), 1.0);
}
