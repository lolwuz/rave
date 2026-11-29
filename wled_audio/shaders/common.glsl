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
