// Shared by light.frag and composite.frag (build.py pastes it in where they say #include "common.glsl").
// Every colour on screen comes from the LED strip (dataTex rows 0/1, histTex) or the show's palette (dataTex row 2).

layout(location = 0) in vec2 vUV;              // 0..1, y up
layout(location = 0) out vec4 fragColor;

layout(std140, binding = 0) uniform U {
    vec4 res;     // full w, full h, light-buffer w, light-buffer h (pixels)
    vec4 tm;      // time (s), dt (s), beat phase 0..1, bpm
    vec4 ages;    // seconds since kick, beat, drop, onset
    vec4 audio;   // bass, mid, treble, volume
    vec4 show;    // blinder hit, intensity, LED count, has top strip
    vec4 cfg;     // look, hdr output, scRGB value of SDR white, highlight peak (in SDR-white units)
    vec4 hist;    // newest history row (fractional), rows in the ring, rows per second, framebuffer y-up
    vec4 avg;     // average LED colour (linear), brightest LED
    vec4 bands[6];
};

layout(binding = 1) uniform sampler2D dataTex;  // 256x4: row 0 bottom strip, row 1 top strip, row 2 palette
layout(binding = 2) uniform sampler2D histTex;  // 256xN ring buffer of the bottom strip, 60 rows per second
layout(binding = 3) uniform sampler2D prevTex;  // light pass: previous light buffer; composite: the new one

const float PI = 3.14159265;
const float Y0 = 0.16;                          // stage look: height of the strip (the stage floor line)

float aspect() { return res.x / max(res.y, 1.0); }
vec2 fbUV(vec2 uv) { return vec2(uv.x, hist.w > 0.5 ? uv.y : 1.0 - uv.y); }
vec3 lin(vec3 c) { return pow(max(c, vec3(0.0)), vec3(2.2)); }
float luma(vec3 c) { return dot(c, vec3(0.2126, 0.7152, 0.0722)); }
float nLeds() { return max(show.z, 1.0); }

vec3 ledRow(float x, float row) {
    float n = nLeds();
    float u = clamp(x * n, 0.5, n - 0.5) / 256.0;
    return lin(texture(dataTex, vec2(u, (row + 0.5) / 4.0)).rgb);
}
vec3 led(float x) { return ledRow(x, 0.0); }
vec3 ledTop(float x) { return ledRow(x, show.w > 0.5 ? 1.0 : 0.0); }
vec3 ledSoft(float x, float w) {
    return (led(x - w) + 2.0 * led(x - 0.5 * w) + 2.0 * led(x) + 2.0 * led(x + 0.5 * w) + led(x + w)) * 0.125;
}
vec3 pal(float t) { return lin(texture(dataTex, vec2((fract(t) * 255.0 + 0.5) / 256.0, 2.5 / 4.0)).rgb); }

vec3 histAt(float x, float age) {
    float n = nLeds();
    float u = clamp(x * n, 0.5, n - 0.5) / 256.0;
    float row = hist.x - clamp(age, 0.0, (hist.y - 3.0) / hist.z) * hist.z;
    return lin(texture(histTex, vec2(u, (row + 0.5) / hist.y)).rgb);
}

float bandAt(float x) {
    float f = clamp(x, 0.0, 1.0) * 23.0;
    int i = int(f);
    int j = min(i + 1, 23);
    return mix(bands[i >> 2][i & 3], bands[j >> 2][j & 3], fract(f));
}

float kickEnv() { return exp(-ages.x * 7.0); }
float beatEnv() { return exp(-ages.y * 4.5); }
float dropEnv() { return exp(-ages.z * 0.7); }

float hash12(vec2 p) {
    vec3 p3 = fract(vec3(p.xyx) * 0.1031);
    p3 += dot(p3, p3.yzx + 33.33);
    return fract((p3.x + p3.y) * p3.z);
}
float vnoise(vec2 p) {
    vec2 i = floor(p);
    vec2 f = fract(p);
    vec2 u = f * f * (3.0 - 2.0 * f);
    return mix(mix(hash12(i), hash12(i + vec2(1.0, 0.0)), u.x),
               mix(hash12(i + vec2(0.0, 1.0)), hash12(i + vec2(1.0, 1.0)), u.x), u.y);
}
float fbm(vec2 p) {
    float s = 0.0;
    float a = 0.5;
    for (int k = 0; k < 4; k++) {
        s += a * vnoise(p);
        p = p * 2.03 + vec2(17.1, 9.2);
        a *= 0.5;
    }
    return s;
}

// ---------------------------------------------------------------- shared scene pieces
// light wall: the strip's recent history, newest in the middle row, flowing out to the top and bottom
float wallCols() { return min(nLeds(), 96.0); }
vec3 wallAt(float x, float d, float rows) {
    float rate = clamp(tm.w, 60.0, 200.0) / 60.0 * 3.0;      // rows per second: three per beat
    vec3 c = histAt(x, max(d - 0.5, 0.0) / rate);
    c *= exp(-d / (rows * 0.42));
    c *= 1.0 + 1.4 * kickEnv() * exp(-d * 0.5) + 0.25 * beatEnv();
    return c;
}

// tunnel: past LED frames as rings, the newest far away at the centre, rushing towards you
vec2 tunnelCentre() {
    float t = tm.x;
    return vec2(0.5 * aspect(), 0.5) + vec2(0.07 * sin(t * 0.31), 0.05 * cos(t * 0.23));
}
vec3 tunnel(vec2 uv, float px) {
    float t = tm.x;
    vec2 p = vec2(uv.x * aspect(), uv.y) - tunnelCentre();
    float r = length(p) + 1e-4;
    float a = atan(p.x, p.y);
    float z = 0.45 / r;                                   // depth
    const float V = 3.2;                                  // depth units per second
    float age = (12.0 - z) / V;
    float spin = t * 0.07 + 0.3 * sin(t * 0.11) + z * 0.05 * sin(t * 0.17);
    float x = abs(fract((a + spin) / (2.0 * PI) + 0.5) * 2.0 - 1.0);   // 0 at the top .. 1 at the bottom
    vec3 c = histAt(x, age);
    // LED tiles: segments around the ring and rings along the depth
    float n = min(nLeds(), 96.0);
    float sx = fract(x * n * 0.5);
    float sz = fract((z + V * t) * 0.9);
    float fwx = max(fwidth(x * n * 0.5), 1e-4);
    float fwz = max(fwidth(z * 0.9), 1e-4);
    float edge = smoothstep(0.0, 0.12 + fwx, sx) * smoothstep(0.0, 0.12 + fwx, 1.0 - sx)
               * smoothstep(0.0, 0.10 + fwz, sz) * smoothstep(0.0, 0.10 + fwz, 1.0 - sz);
    c *= 0.35 + 0.95 * edge;
    // a rim of light runs down the tunnel with every kick
    float front = exp(-pow((age - ages.x) * 7.0, 2.0)) * kickEnv();
    c *= 1.0 + 2.5 * front;
    // depth haze and the light at the end of the tunnel
    c *= smoothstep(0.015, 0.16, r);
    c += avg.rgb * exp(-r * 14.0) * (0.8 + 2.5 * kickEnv());
    return c;
}

// liquid: the strip as a living ring of light (MilkDrop-style waveform)
vec3 liquidRing(vec2 uv, float thick) {
    float t = tm.x;
    vec2 p = vec2((uv.x - 0.5) * aspect(), uv.y - 0.5);
    float r = length(p);
    float a = atan(p.x, p.y) + t * 0.12;
    float x = abs(fract(a / (2.0 * PI) + 0.5) * 2.0 - 1.0);
    float R = 0.19 + 0.025 * sin(t * 0.7) + 0.11 * bandAt(x) * (0.5 + 0.8 * show.y) + 0.05 * kickEnv();
    float d = (r - R) / thick;
    return led(x) * exp(-d * d);
}


// ---------------------------------------------------------------- LED-matrix family (like the light wall)
// rounded-square LED mask for a cell-local coordinate l (-0.5..0.5)
float squareMask(vec2 l, float aa) {
    vec2 q = abs(l) - vec2(0.27);
    return 1.0 - smoothstep(-aa, aa, length(max(q, vec2(0.0))) - 0.12);
}

// curtain: round LEDs, the newest light at the top row, raining down
float curtainCols() { return min(nLeds(), 96.0); }
vec3 curtainAt(float x, float d, float rows) {
    float rate = clamp(tm.w, 60.0, 200.0) / 60.0 * 4.0;      // four rows per beat
    vec3 c = histAt(x, max(d - 0.5, 0.0) / rate);
    c *= exp(-d / (rows * 0.55));
    c *= 1.0 + 1.6 * kickEnv() * exp(-d * 0.6) + 0.25 * beatEnv();
    return c;
}

// light floor: an LED dance floor in perspective; the newest row at your feet, running off
// towards a glowing horizon (and mirrored faintly in the haze above it)
const float HZ = 0.60;
vec3 floorAt(vec2 uv, bool sharp) {
    float y = HZ - uv.y;
    if (y <= 0.001) return vec3(0.0);
    float z = 0.30 / y;                                      // depth: 0.5 at the bottom edge
    float cols = min(nLeds(), 64.0);
    float gx = ((uv.x - 0.5) * aspect() * z / 1.7 + 0.5) * cols;
    float gz = (z - 0.5) * 5.0;                              // rows from the front edge
    if (gx < 0.0 || gx > cols || gz < 0.0) return vec3(0.0);
    vec2 g = vec2(gx, gz);
    vec2 cell = sharp ? floor(g) + 0.5 : g;
    float rate = clamp(tm.w, 60.0, 200.0) / 60.0 * 3.0;
    vec3 c = histAt(cell.x / cols, cell.y / rate);
    c *= exp(-cell.y / 30.0);                                // haze in the distance
    c *= 1.0 + 1.5 * kickEnv() * exp(-cell.y * 0.35) + 0.25 * beatEnv();
    if (sharp) {
        vec2 l = fract(g) - 0.5;
        vec2 fw = max(fwidth(g), vec2(1e-4));
        vec2 e = smoothstep(vec2(0.04), vec2(0.04) + 0.1 + fw, vec2(0.5) - abs(l));
        float m = e.x * e.y * (1.0 + 1.2 * exp(-dot(l, l) * 8.0));
        m = mix(m, 0.75, clamp(max(fw.x, fw.y) * 2.0 - 0.6, 0.0, 1.0));   // far away: tiles blur together
        c *= m;
    }
    return c;
}
vec3 floorSky(vec2 uv) {
    float h = uv.y - HZ;
    vec3 c = floorAt(vec2(uv.x, HZ - h * 1.6), false) * 0.10 * exp(-h * 7.0);     // reflection in the haze
    c += avg.rgb * exp(-abs(h) * 45.0) * (0.5 + 1.2 * kickEnv());                 // the horizon glows
    return c;
}

// LED EQ: chunky meter bars in the strip's own colours, bass in the middle, peak caps that
// hang for a moment, reflected in the floor
float eqCols() { return min(nLeds(), 40.0); }
const float EQ0 = 0.22;
float eqLevel(float x, float age) {
    float b = bandAt(abs(x - 0.5) * 2.0);
    float l = sqrt(luma(histAt(x, age))) * 1.25;
    return clamp(max(l, age < 0.02 ? b : 0.0), 0.0, 1.0);
}
vec3 eqAt(float x, float row, float rowsUp) {
    float h = eqLevel(x, 0.0) * rowsUp;
    float pk = h;
    for (int k = 1; k <= 5; k++) pk = max(pk, eqLevel(x, float(k) * 0.1) * rowsUp);
    vec3 c = histAt(x, 0.0);
    float m = max(max(c.r, c.g), c.b);
    vec3 hue = m > 1e-4 ? c / m : pal(x * 0.3 + tm.x * 0.01);
    // the strip's colour at full saturation, a bit brighter towards the top of each bar
    if (row < h) return hue * (0.12 + 0.38 * row / max(h, 1.0)) * (1.0 + 0.6 * kickEnv());
    if (row < pk + 1.0 && row >= pk) return mix(hue, vec3(1.0), 0.3) * 0.55;          // the peak cap
    return vec3(0.0);
}

// hive: hexagonal LED panels; the newest light in the centre, spreading out in rings
vec4 hexCell(vec2 p) {
    const vec2 s = vec2(1.0, 1.7320508);
    vec4 hC = floor(vec4(p, p - vec2(0.5, 1.0)) / s.xyxy) + 0.5;
    vec4 h = vec4(p - hC.xy * s, p - (hC.zw + 0.5) * s);
    return dot(h.xy, h.xy) < dot(h.zw, h.zw) ? vec4(h.xy, hC.xy * s) : vec4(h.zw, (hC.zw + 0.5) * s);
}
float hexDist(vec2 p) {
    p = abs(p);
    return max(dot(p, normalize(vec2(1.0, 1.7320508))), p.x);
}
vec3 hiveAt(vec2 uv, bool sharp) {
    const float N = 13.0;                                    // hexes per screen height
    vec2 P = vec2((uv.x - 0.5) * aspect(), uv.y - 0.5) * N;
    vec4 hc = hexCell(P);
    vec2 ctr = sharp ? hc.zw : P;
    float r = length(ctr) / N;
    float x = abs(fract(atan(ctr.x, ctr.y) / (2.0 * PI) + 0.5) * 2.0 - 1.0);
    float v = 0.32 * clamp(tm.w, 60.0, 200.0) / 120.0;       // rings travel with the tempo
    vec3 c = histAt(x, r / v);
    c *= exp(-r * 1.6) * (1.0 + 1.6 * kickEnv() * exp(-r * 7.0) + 0.25 * beatEnv());
    if (sharp) {
        float aa = 1.5 * N / res.y;
        float d = hexDist(hc.xy);
        c *= (1.0 - smoothstep(0.40 - aa, 0.40 + aa, d)) * (1.0 + 1.4 * exp(-dot(hc.xy, hc.xy) * 9.0));
    }
    return c;
}
