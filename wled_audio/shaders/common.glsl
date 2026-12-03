// Shared by light.frag and composite.frag (build.py pastes it in where they say #include "common.glsl").
// Every colour on screen comes from the LED strip (dataTex rows 0/1, histTex) or the show's palette (dataTex row 2).

#include "base.glsl"

layout(binding = 1) uniform sampler2D dataTex;  // 256x4: row 0 bottom strip, row 1 top strip, row 2 palette, row 3 audio waveform
layout(binding = 2) uniform sampler2D histTex;  // 256xN ring buffer of the bottom strip, 60 rows per second
layout(binding = 3) uniform sampler2D prevTex;  // light pass: previous light buffer; composite: the new one

const float Y0 = 0.16;                          // stage look: height of the strip (the stage floor line)

vec3 lin(vec3 c) { return pow(max(c, vec3(0.0)), vec3(2.2)); }
float nLeds() { return max(show.z, 1.0); }
float level() { return song.x; }                // how big this part of the song is
float tscale() { return max(fx2.w, 0.3); }      // flashes last a share of the beat, like on the strip
// the newest audio as a waveform, -1..1 (x = 0..1 spans about 20 ms, triggered so it stands still)
float wave(float x) { return texture(dataTex, vec2((clamp(x, 0.0, 1.0) * 255.0 + 0.5) / 256.0, 3.5 / 4.0)).r * 2.0 - 1.0; }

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
// (textureLod: the palette is also read inside loops, where Direct3D allows no automatic mip level)
vec3 pal(float t) { return lin(textureLod(dataTex, vec2((fract(t) * 255.0 + 0.5) / 256.0, 2.5 / 4.0), 0.0).rgb); }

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

float kickEnv() { return exp(-ages.x * 7.0 / tscale()); }
float beatEnv() { return exp(-ages.y * 4.5 / tscale()); }
float dropEnv() { return exp(-ages.z * 0.7); }
float snareEnv() { return exp(-ages2.x * 9.0 / tscale()); }
float hatEnv() { return exp(-ages2.y * 16.0); }
float downEnv() { return exp(-ages2.z * 3.0 / tscale()); }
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

// ---------------------------------------------------------------- light wall patterns
// What the wall plays besides the strip's history: whole tiles only, in the show's colours, in
// step with the beat. `cell` is the centre of a tile: x in columns from the left, y in rows from
// the middle row (up is positive).
float bpos() { return beat.x + tm.z; }                     // beats so far, running smoothly
float live() { return beat.w; }                            // 1 while music plays, 0 in silence
int upTo(int n) { return n + int(min(tm.x, 0.0)); }        // n, but not a constant: the Direct3D compiler would unroll a long loop (slow to build)
float peakAt(float x) {
    float f = clamp(x, 0.0, 1.0) * 23.0;
    int i = int(f);
    int j = min(i + 1, 23);
    return mix(peaks[i >> 2][i & 3], peaks[j >> 2][j & 3], fract(f));
}
// one of the show's colours for a random number h: mostly the key and the fill colour, now and
// then the accent, the rest from six steps of the palette
// The show holds its colours back (wallfx2.w): a quiet part plays in the key colour and a dim
// shade of it, a bigger part gets the fill colour, then the accent and the whole palette, and
// only the biggest parts get white.
float wpos() { return wallfx3.x + wallfx3.y; }             // the patterns' own clock: beats, but half as fast in a calm part and faster in a drop or a build-up
float wI() { return wallfx.w; }                            // how intense this turn is: more tiles, more shapes, more colours
float rich() { return wallfx2.w; }
vec3 K() { return keyCol.rgb; }
vec3 F() { return mix(keyCol.rgb * 0.4, fillCol.rgb, smoothstep(0.2, 0.5, rich())); }
vec3 A() { return mix(F(), accCol.rgb, smoothstep(0.45, 0.75, rich())); }
vec3 hot(float w) { return mix(A(), vec3(1.0), w * smoothstep(0.5, 1.0, rich())); }
vec3 swatch(float h) {
    if (h < 0.30) return K();
    if (h < 0.55) return F();
    if (h < 0.68) return A();
    return mix(h < 0.84 ? K() : F(), pal(floor((h - 0.68) / 0.32 * 6.0) / 6.0 + 0.04), smoothstep(0.55, 0.85, rich()));
}

// blocks: a dance floor. Squares of tiles in the show's colours; on every beat half of them (a
// checkerboard) take a new colour and light up, then settle.
vec3 wallBlocks(vec2 cell, float cols) {
    float k = max(2.0, floor(cols / (10.0 + 4.0 * fract(fx.z * 3.0)) + 0.5));   // tiles per block: every song its own size
    vec2 b = floor(vec2(cell.x - cols * 0.5, cell.y) / k);
    float bp = (wpos() + mod(b.x + b.y, 2.0)) * 0.5;       // a block keeps its colour for two beats
    float n = mod(floor(bp), 512.0);
    float since = fract(bp) * 2.0;                         // beats since this block changed
    vec3 c = swatch(hash12(b * 1.37 + vec2(n * 7.31, n * 3.17)));
    float lit = step(hash12(b * 2.11 + vec2(9.7, n * 1.13)), 0.30 + 0.70 * wI());   // small parts leave blocks dark
    return c * lit * (0.42 + (0.5 * exp(-since * 3.0) + 0.25 * kickEnv()) * live());
}

// rings: square bands around the middle that step outwards a band a beat; every kick sends a
// bright square ring out, every snare a diamond.
vec3 wallRings(vec2 cell, float cols) {
    vec2 p = vec2(cell.x - cols * 0.5, cell.y);
    float d = max(abs(p.x), abs(p.y));
    float w = max(2.0, floor(cols / 24.0 + 0.5));          // band width in tiles
    float bp = wpos();
    float slide = floor(bp) + smoothstep(0.0, 0.3, fract(bp));     // it moves at the start of the beat, then holds
    float band = floor(d / w - slide);
    vec3 c = swatch(hash12(vec2(mod(band, 512.0) * 3.7 + 11.0, fx.z * 91.0)))
           * (0.14 + 0.24 * wI()) * (0.55 + 0.45 * mod(band, 2.0));
    float speed = cols * 0.5 / (120.0 / clamp(tm.w, 60.0, 200.0));  // tiles per second: the middle to the side in two beats
    float dd = abs(p.x) + abs(p.y);
    vec3 hot = hot(0.35);
    for (int k = 0; k < 4; k++) {
        float a = kicks[k];
        if (a < 3.0) c += hot * (1.0 - smoothstep(0.6, 1.4, abs(d - a * speed))) * exp(-a * 1.6) * 1.3;
        a = snares[k];
        if (a < 3.0) c += K() * (1.0 - smoothstep(0.6, 1.4, abs(dd - a * speed * 1.3))) * exp(-a * 2.2) * 0.9;
    }
    return c;
}

// chevrons: arrow stripes in the key and the fill colour that march a stripe a beat (up in one
// part of the song, down in the next). Kicks pump them; snares light the dark stripes between.
vec3 wallChevron(vec2 cell, float cols) {
    vec2 p = vec2(cell.x - cols * 0.5, cell.y);
    float w = max(2.0, floor(cols / 20.0 + 0.5));          // stripe width in tiles
    float dir = fract(fx.w * 4.0) < 0.5 ? 1.0 : -1.0;
    float bp = wpos();
    float slide = floor(bp) + smoothstep(0.0, 0.35, fract(bp));
    float m4 = mod(floor((abs(p.x) + dir * p.y) / w - slide), 4.0);
    float pump = 0.5 + 0.2 * wI() + 0.45 * kickEnv() * live();
    if (m4 < 0.5) return K() * pump;
    if (m4 > 1.5 && m4 < 2.5) return F() * pump * smoothstep(0.25, 0.55, wI());   // small parts: one colour
    return A() * (0.02 + 0.8 * snareEnv() * live());
}

// spectrum: the sound itself. Bars two tiles wide, bass in the middle, growing up and down from
// the middle row; a cap rides on each bar's peak.
vec3 wallSpectrum(vec2 cell, float cols, float rows) {
    vec2 p = vec2(cell.x - cols * 0.5, cell.y);
    float ax = abs(p.x);
    if (mod(floor(ax), 3.0) > 1.5) return vec3(0.0);       // the dark tile between two bars
    float nbars = max(1.0, floor(cols / 6.0));
    float f = (floor(ax / 3.0) + 0.5) / nbars;             // 0 bass (middle) .. 1 treble (the sides)
    if (f > 1.0) return vec3(0.0);
    float top = max(rows * 0.5 - 1.0, 2.0);                // tiles a full bar reaches
    float r = abs(p.y);
    float h = max(bandAt(f) * top, 1.0);                   // the middle row always glows
    float pk = floor(peakAt(f) * top);
    float t = r / top;
    if (r < h) return mix(K(), F(), smoothstep(0.15, 0.75, t)) * (0.4 + 0.5 * t) * (1.0 + 0.5 * kickEnv());
    if (pk >= 1.0 && r > pk && r < pk + 1.0) return hot(0.4) * 0.8;
    return vec3(0.0);
}

// ---- twelve more. p is the tile's place seen from the middle of the wall (columns, rows).
// checker: two colours in a checkerboard that swap on every beat; the squares that just lit pop
vec3 wallChecker(vec2 p, float cols) {
    float k = max(2.0, floor(cols / 12.0 + 0.5));
    vec2 b = floor(p / k);
    float pop = exp(-fract(wpos()) * 4.0) * live();
    if (mod(b.x + b.y + floor(wpos()), 2.0) > 0.5) {
        vec3 c = mix(K(), A(), beat.y < 0.5 ? pop : 0.0);    // the first beat of a bar lands in the accent colour
        return c * (0.42 + 0.18 * wI() + 0.55 * pop);
    }
    return F() * (0.16 + 0.22 * wI());
}

// scanner: a bar of light swings from side to side, there and back in two bars, with a tail
// that is longest where it moves fastest
vec3 scanBar(float x, float cols, float ph, vec3 col) {
    float u = wpos() / 8.0 * 2.0 * PI + ph;
    float v = cos(u);
    float behind = (sin(u) * (cols * 0.5 - 1.0) - x) * sign(v);
    if (behind < -0.5) return vec3(0.0);
    float tail = exp(-behind / (cols * 0.30 * abs(v) + 0.5));
    return mix(F(), col, tail) * tail * 0.8
         + hot(0.5) * (1.0 - smoothstep(0.5, 2.5, behind));
}
vec3 wallScanner(vec2 p, float cols) {
    // three bars a third of the way apart: when one turns at the side, the others cross the middle
    vec3 c = F() * 0.05 + scanBar(p.x, cols, 0.0, K()) + scanBar(p.x, cols, 2.094, F());
    c += scanBar(p.x, cols, 4.189, A()) * smoothstep(0.45, 0.75, wI());
    return c * (0.82 + 0.18 * mod(floor(p.y), 2.0)) * (1.0 + 0.5 * kickEnv() * live());
}

// rain: drops of light fall down the columns, tile by tile, each at its own pace
vec3 wallRain(vec2 cell, vec2 p, float rows) {
    float col = floor(cell.x);
    vec3 c = vec3(0.0);
    for (int k = 0; k < 2; k++) {
        float h1 = hash12(vec2(col, 3.1 + float(k) * 7.7));
        float h2 = hash12(vec2(col * 1.7 + 0.3, 9.3 + float(k) * 2.9));
        if (k == 1 && h2 > wI()) continue;                              // big parts: a second drop in most columns
        float tail = rows * (0.25 + 0.25 * h1);
        float head = rows * 0.5 - floor(fract(h1 + wpos() / (2.0 + floor(h2 * 3.0))) * (rows + tail));
        float d = p.y - head;                                              // tiles above the drop's head
        if (d >= 0.0 && d < tail) {
            float f = 1.0 - d / tail;
            c += swatch(fract(h1 * 7.0 + h2)) * f * f * 0.9 + vec3(0.6) * step(d, 1.0);
        }
    }
    return c * (1.0 + 0.4 * kickEnv() * live());
}

// mirror ball: spots of light drift across the wall in rows, every other row the other way;
// single tiles glitter, more of them on every hi-hat
vec3 wallMirrorBall(vec2 cell, vec2 p, float cols, float rows) {
    vec3 c = F() * (0.03 + 0.03 * wI());
    float t = wpos() / 4.0;
    int spots = upTo(14);
    for (int k = 0; k < spots; k++) {
        float fk = float(k);
        float h1 = hash12(vec2(fk, 1.3)), h2 = hash12(vec2(fk, 5.9)), h3 = hash12(vec2(fk, 8.4));
        if (h3 > 0.4 + 0.6 * wI()) continue;
        float dirn = mod(fk, 2.0) < 0.5 ? 1.0 : -1.0;
        float x = (fract(h1 + dirn * t * (0.20 + 0.15 * h3)) - 0.5) * (cols + 8.0);
        float y = (h2 - 0.5) * rows * 0.9 + sin(x / cols * 3.0 + fk) * rows * 0.08;
        vec2 d = p - vec2(x, y);
        float r = 1.3 + 1.4 * h3;
        c += mix(vec3(1.0, 0.95, 0.85), swatch(h2), 0.5) * exp(-dot(d, d) / (r * r)) * 0.9;
    }
    float g = hash12(cell + floor(tm.x * 9.0) * 17.3);
    c += vec3(0.8) * step(1.0 - 0.012 * (1.0 + 3.0 * hatEnv()) * (0.4 + wI()), g) * live();
    return c;
}

// plasma: slow clouds of the palette's colours in clear steps, breathing with the beat
vec3 wallPlasma(vec2 p, float cols) {
    float t = wpos() * 0.25;
    vec2 q = p / cols * 6.0;
    float v = sin(q.x * 1.3 + t * 1.1) + sin(q.y * 1.7 - t * 0.8) + sin((q.x + q.y) * 0.9 + t * 0.6)
            + sin(length(q - 2.0 * vec2(sin(t * 0.5), cos(t * 0.4))) * 1.6 - t);
    v = floor((v * 0.125 + 0.5) * 7.0);
    vec3 c = mod(v, 3.0) < 0.5 ? K() : (mod(v, 3.0) < 1.5 ? F() : pal(v / 7.0 + fx.z));
    return c * (0.24 + 0.22 * wI() + 0.08 * v / 7.0 + 0.22 * beatEnv() * live());
}

// diamonds: a lattice of diamonds; the two kinds swell in turn, one on each beat
vec3 wallDiamonds(vec2 p, float cols) {
    float k = max(4.0, floor(cols / 7.0 + 0.5));
    vec2 uv2 = vec2(p.x + p.y, p.x - p.y) / k;
    vec2 id = floor(uv2);
    vec2 f = abs(fract(uv2) - 0.5) * 2.0;
    float m = max(f.x, f.y);                                               // 0 in the middle of a diamond .. 1 at its edge
    float par = mod(id.x + id.y, 2.0);
    float env = exp(-fract((wpos() + par) * 0.5) * 5.0) * live();
    vec3 c = (par < 0.5 ? K() : F()) * step(m, 0.32 + 0.22 * wI() + 0.42 * env) * (0.45 + 0.55 * env);
    return c + A() * step(0.86, m) * 0.10;                          // the seams glow a little
}

// chase: lanes of running lights, every other lane the other way, a tile every sixteenth note
vec3 wallChase(vec2 cell, vec2 p, float cols) {
    if (mod(floor(p.y), 3.0) > 1.5) return vec3(0.0);                      // a dark row between the lanes
    float lane = floor(p.y / 3.0);
    float dir = mod(lane, 2.0) < 0.5 ? 1.0 : -1.0;
    float L = max(3.0, floor(cols / 10.0));
    float m = mod(floor(cell.x) - dir * floor(wpos() * 4.0) + floor(hash12(vec2(lane, 4.2)) * 2.0 * L), 2.0 * L);
    if (m >= L) return A() * 0.03;
    float head = dir > 0.0 ? L - 1.0 - m : m;                              // 0 at the tile in front
    vec3 c = mod(lane, 2.0) < 0.5 ? K() : F();
    return c * (0.32 + 0.22 * wI() + 0.5 * exp(-head * 0.8) + 0.35 * kickEnv() * live());
}

// pinwheel: blades in two colours turn a step on every beat; each kick sends a wave of light out along them
vec3 wallPinwheel(vec2 p, float cols) {
    float n = 6.0 + 2.0 * floor(fract(fx.z * 5.0) * 3.0);                 // 6, 8 or 10 blades
    float bp = wpos();
    float way = fract(fx.w * 2.0) < 0.5 ? 1.0 : -1.0;
    float a = atan(p.y, p.x) + way * (floor(bp) + smoothstep(0.0, 0.4, fract(bp))) * PI / n;
    float r = length(p);
    vec3 c = mod(floor(a / (2.0 * PI) * n), 2.0) < 0.5 ? K() : F() * 0.7;
    float w = (r - kicks[0] * cols * 0.5 * clamp(tm.w, 60.0, 200.0) / 120.0) / 3.0;
    c *= (0.36 + 0.22 * wI() + 0.7 * exp(-w * w) * exp(-kicks[0] * 1.5) * live())
       * (0.78 + 0.22 * mod(floor(r / 3.0), 2.0));                        // rings of tiles, one a touch darker than the next
    return c + hot(0.4) * step(r, 1.6) * (0.4 + 0.8 * kickEnv());
}

// ribbons: waves of light cross the wall; the bass makes them taller
vec3 ribbon(vec2 p, float cols, float rows, float f, float sp, float ph, vec3 col, float th) {
    float amp = rows * (0.20 + 0.16 * wI() + 0.10 * audio.x * live());
    float y = amp * sin(p.x / cols * 2.0 * PI * f + wpos() * sp + ph);
    vec3 c = col * (1.0 - smoothstep(th - 0.5, th + 0.5, abs(p.y - y)));
    if (p.y * y > 0.0 && abs(p.y) < abs(y)) c += col * 0.16;               // the space under a ribbon glows
    return c;
}
vec3 wallRibbons(vec2 p, float cols, float rows) {
    vec3 c = ribbon(p, cols, rows, 1.0, 0.55, 0.0, K(), 1.6)
           + ribbon(p, cols, rows, 1.5, -0.4, 2.0, F(), 1.6) * 0.9;
    c += ribbon(p, cols, rows, 2.5, 0.8, 4.0, A(), 0.8) * smoothstep(0.5, 0.8, wI());
    return c * (0.7 + 0.4 * kickEnv() * live());
}

// pops: every kick opens three squares somewhere on the wall, every snare a cross
vec3 wallPops(vec2 cell, vec2 p, float cols, float rows) {
    vec3 c = F() * (0.04 + 0.12 * step(mod(floor(cell.x), 4.0), 0.5) * step(mod(floor(p.y), 4.0), 0.5));
    float speed = cols * 0.13 * clamp(tm.w, 60.0, 200.0) / 60.0;           // tiles per second
    vec2 area = vec2(cols, rows) * 0.9;
    for (int k = 0; k < 4; k++) {
        float a = kicks[k];
        if (a < 1.6) {
            for (int j = 0; j < 3; j++) {
                float sd = kseed[k] + float(j) * 13.7;
                vec2 o = floor((vec2(hash12(vec2(sd, 1.7)), hash12(vec2(sd, 9.1))) - 0.5) * area) + 0.5;
                float d = max(abs(p.x - o.x), abs(p.y - o.y));
                c += swatch(fract(sd * 0.137)) * ((1.0 - smoothstep(0.5, 1.5, abs(d - a * speed))) * exp(-a * 2.6) * 1.4
                                                  + step(d, a * speed) * exp(-a * 4.5) * 1.0);
            }
        }
        a = snares[k];
        if (a < 2.0) {
            vec2 dd = abs(p - floor((vec2(hash12(vec2(sseed[k], 2.9)), hash12(vec2(sseed[k], 6.3))) - 0.5) * area) - 0.5);
            c += hot(0.3) * step(min(dd.x, dd.y), 0.75) * step(max(dd.x, dd.y), a * speed * 1.4) * exp(-a * 3.0);
        }
    }
    return c;
}

// shutters: slats that jump to a new height on every beat, from the floor and from the ceiling in turn
float shutterH(float s, float n) { return (2.0 + floor(hash12(vec2(s * 1.9 + 3.0, mod(n, 512.0) * 1.31)) * 3.0)) * 0.25; }
vec3 wallShutters(vec2 p, float cols, float rows) {
    float W = max(3.0, floor(cols / 12.0 + 0.5));
    if (mod(floor(p.x), W) > W - 1.5) return vec3(0.0);                    // a dark column between the slats
    float s = floor(p.x / W);
    float bp = wpos();
    float h = mix(shutterH(s, floor(bp) - 1.0), shutterH(s, floor(bp)), smoothstep(0.0, 0.3, fract(bp)))
            * (0.45 + 0.55 * wI()) * rows;
    bool up = mod(s, 2.0) < 0.5;
    float y = up ? p.y + rows * 0.5 : rows * 0.5 - p.y;                    // tiles from the edge the slat hangs on
    if (y > h) return vec3(0.0);
    vec3 c = (up ? K() : F()) * (0.30 + 0.5 * exp(-(h - y) * 0.25) + 0.3 * kickEnv() * live());
    return h - y < 1.0 ? hot(0.45) * 0.9 : c;       // the front edge is the brightest
}

// warp: streaks of light fly out from the middle, faster and longer the further they get
vec3 wallWarp(vec2 p, float cols) {
    vec3 c = hot(0.3) * exp(-dot(p, p) / 5.0) * (0.3 + 0.7 * kickEnv())
           + F() * 0.05;
    float R = cols * 0.62;
    int streaks = upTo(64);
    for (int k = 0; k < streaks; k++) {
        float fk = float(k);
        float h1 = hash12(vec2(fk, 2.3)), h2 = hash12(vec2(fk, 6.1)), h3 = hash12(vec2(fk, 9.7));
        if (h3 > 0.5 + 0.5 * wI()) continue;
        float ph = fract(h2 + wpos() / (2.0 + floor(h1 * 3.0)));
        float r = ph * ph * R;
        float an = (h1 + fk / 64.0) * 2.0 * PI + fx.z * 6.0;
        vec2 dir = vec2(cos(an), sin(an));
        float along = dot(p, dir);
        if (abs(p.x * dir.y - p.y * dir.x) > 0.75 || along > r + 0.5 || along < r * (1.0 - 0.55 * ph) - 0.5) continue;
        c += mix(swatch(h3 * 2.7), vec3(1.0), smoothstep(r - 1.5, r, along) * 0.7) * (0.35 + 1.0 * ph);
    }
    return c * (1.0 + 0.4 * kickEnv() * live());
}

// What every pattern shares, so the wall stays one show:
// - the strip's own show runs through it, flowing out from the middle row as it always did: its
//   light is what shows a pattern, and where the strip is dark the tiles are black
// - a pulse of brightness leaves the middle row on every beat and travels up and down
// - how intense this turn is (wallfx.w): besides what the pattern does with it itself, the tiles
//   are brighter, and near the top every kick throws a square ring over it and hi-hats glitter
// - the phrase: the wall goes dark for the last half beat of sixteen bars (wallfx3.z)
// - the big moments: a build-up closes in from the sides, the drop bursts out of the middle, a
//   blinder hit makes the tiles themselves burn brighter
vec3 wallMoments(vec3 c, vec2 cell, float cols, float rows, int n) {
    vec2 p = vec2(cell.x - cols * 0.5, cell.y);
    float ax = abs(p.x);
    float I = wallfx.w;
    vec3 h = wallAt(clamp(cell.x / cols, 0.0, 1.0), abs(cell.y), rows);
    float lit = smoothstep(0.0, 0.3, max(max(h.r, h.g), h.b));
    c = c * (0.05 + 0.55 * lit) + h * 0.6;
    float wave = exp(-fract(bpos() - abs(p.y) / 6.0) * 3.5);                 // six rows a beat
    c *= (0.45 + 0.55 * I) * (0.7 + 0.6 * wave * live()) * (0.55 + 0.45 * live());
    c = max(c - 0.01, vec3(0.0));                                            // true black below a glimmer
    if (n != 2 && n != 14) {
        float d = max(ax, abs(p.y));
        float speed = cols * 0.5 / (120.0 / clamp(tm.w, 60.0, 200.0));
        float ring = (1.0 - smoothstep(0.6, 1.4, abs(d - kicks[0] * speed))) * exp(-kicks[0] * 1.8);
        c += hot(0.4) * ring * smoothstep(0.8, 1.0, I) * 0.3 * live();
    }
    float g = hash12(cell + floor(tm.x * 9.0) * 17.3);
    c += vec3(0.5) * step(1.0 - 0.02 * hatEnv(), g) * smoothstep(0.75, 0.95, I) * live();
    c *= 1.0 - 0.92 * wallfx3.z;
    float b = song.z;
    if (b > 0.02) {
        float front = (1.0 - 0.8 * b) * cols * 0.5;        // the columns outside this are closed
        if (ax > front) {
            // the closed part stutters between its odd and even columns: twice a beat, then four and eight times
            float rate = b < 0.5 ? 2.0 : (b < 0.8 ? 4.0 : 8.0);
            float on = mod(floor(bpos() * rate) + floor(ax), 2.0);
            float edge = 1.0 - smoothstep(0.0, 2.0, ax - front);              // the front itself is the brightest
            c = mix(keyCol.rgb, vec3(1.0), 0.12 + 0.6 * edge) * ((0.05 + 0.10 * b) * on + 0.5 * edge);
        }
    }
    float beatLen = 60.0 / clamp(tm.w, 60.0, 200.0);
    if (song.w > 0.0) c *= smoothstep(0.25, 0.5, song.w / beatLen);   // known drop: dark for the last quarter beat
    // the drop: the wall is dark but for a square that bursts out of the middle in three quarters
    // of a beat, a warm white front on its edge and a short flash inside
    float bt = ages.z / beatLen;
    if (bt < 1.5) {
        float r = max(ax / (cols * 0.5), abs(p.y) / (rows * 0.5));
        float R = bt / 0.75;
        float flash = max(1.0 - ages.z / 0.2, 0.0);
        c = mix(c, vec3(1.0, 0.94, 0.85), flash * flash * 0.2) * step(r, R);
        c += vec3(1.0, 0.94, 0.85) * (1.0 - smoothstep(0.0, 0.07, abs(r - R))) * step(R, 1.1) * 0.45;
    }
    return c * (1.0 + 0.6 * clamp(show.x * show.x, 0.0, 1.0));       // unlit tiles stay unlit
}

vec3 wallPattern(int n, vec2 cell, vec2 p, float cols, float rows) {
    if (n == 1) return wallBlocks(cell, cols);
    if (n == 2) return wallRings(cell, cols);
    if (n == 3) return wallChevron(cell, cols);
    if (n == 4) return wallSpectrum(cell, cols, rows);
    if (n == 5) return wallChecker(p, cols);
    if (n == 6) return wallScanner(p, cols);
    if (n == 7) return wallRain(cell, p, rows);
    if (n == 8) return wallMirrorBall(cell, p, cols, rows);
    if (n == 9) return wallPlasma(p, cols);
    if (n == 10) return wallDiamonds(p, cols);
    if (n == 11) return wallChase(cell, p, cols);
    if (n == 12) return wallPinwheel(p, cols);
    if (n == 13) return wallRibbons(p, cols, rows);
    if (n == 14) return wallPops(cell, p, cols, rows);
    if (n == 15) return wallShutters(p, cols, rows);
    return wallWarp(p, cols);
}

// one pattern of the wall at g (x in columns, y in rows from the middle): 0 is the strip's own
// history. In a finale a second pattern plays over it (wallfx2.xy: which, and how strongly).
vec3 wallOne(int n, vec2 g, float cols, float rows, bool layered) {
    if (n == 0) return wallAt(clamp(g.x / cols, 0.0, 1.0), abs(g.y), rows);
    vec2 cell = floor(g) + 0.5;
    vec2 p = vec2(cell.x - cols * 0.5, cell.y);
    int over = int(wallfx2.x + 0.5);
    float amt = layered && over > 0 && over != n ? wallfx2.y : 0.0;
    vec3 c = wallPattern(n, cell, p, cols, rows);
    if (amt > 0.01) {
        // only the drop's patterns play on top (each pattern called here is built a second time: slow to start)
        vec3 a = over == 2 ? wallRings(cell, cols) : (over == 12 ? wallPinwheel(p, cols) : (over == 14 ? wallPops(cell, p, cols, rows) : wallWarp(p, cols)));
        c = c * (1.0 - 0.3 * amt) + a * amt * 0.8;
    }
    return wallMoments(c, cell, cols, rows, n);
}

// the wall: its pattern, or one pattern handing over to the next. Going up in the song the new
// one comes out of the middle (a row, a column or a square) and pushes the old one off; going
// down it closes in from the edges or falls in from the top; on the same level it slides in from
// the side, sweeps across or flips in block by block or tile by tile. A bright front runs along
// the line between them.
vec3 wallTile(vec2 g, float cols, float rows) {
    int cur = int(beat.z + 0.5);
    float pr = min(wallfx.y, 1.0);
    int prev = int(wallfx.x + 0.5);
    int kind = int(wallfx.z + 0.5);
    vec2 cell = floor(g) + 0.5;
    vec2 q = vec2(cell.x - cols * 0.5, cell.y) / (vec2(cols, rows) * 0.5);  // -1..1 across the wall
    float e = pr * pr * (3.0 - 2.0 * pr);
    float reach;
    vec2 oldShift = vec2(0.0), newShift = vec2(0.0);
    if (kind == 0) { reach = abs(q.y); oldShift.y = sign(q.y) * floor(e * rows * 0.5); }           // out of the middle row, up and down
    else if (kind == 1) { reach = abs(q.x); oldShift.x = sign(q.x) * floor(e * cols * 0.5); }      // out of the middle column, sideways
    else if (kind == 2) reach = max(abs(q.x), abs(q.y));                                           // a square opens
    else if (kind == 3) { reach = q.x * 0.5 + 0.5; oldShift.x = floor(e * cols); newShift.x = oldShift.x - cols; }   // pushed in from the left
    else if (kind == 4) reach = (q.x * 0.6 + q.y * 0.4) * 0.5 + 0.5;                               // a slanted sweep
    else if (kind == 5) reach = hash12(floor(vec2(cell.x - cols * 0.5, cell.y) / 4.0) + 7.0);      // block by block
    else if (kind == 6) reach = 1.0 - max(abs(q.x), abs(q.y));                                     // closes in from the edges
    else if (kind == 7) { reach = 0.5 - q.y * 0.5; oldShift.y = -floor(e * rows); newShift.y = oldShift.y + rows; }  // falls in from the top
    else reach = hash12(cell * 1.31 + 3.0);                                                        // tile by tile
    float front = e * 1.03;
    bool isNew = pr >= 1.0 || reach < front;
    vec3 c = wallOne(isNew ? cur : prev, pr >= 1.0 ? g : (isNew ? g - newShift : g - oldShift), cols, rows, isNew);
    return c + hot(0.5) * (1.0 - smoothstep(0.0, 0.06, abs(reach - front))) * sin(pr * PI) * 0.9;
}

// tunnel: past LED frames as rings, the newest far away at the centre, rushing towards you
vec2 tunnelCentre() {
    float t = tm.x;
    return vec2(0.5 * aspect(), 0.5) + vec2(0.07 * sin(t * 0.31) + 0.05 * fx.x, 0.05 * cos(t * 0.23));
}
vec3 tunnel(vec2 uv, float px) {
    float t = tm.x;
    vec2 p = vec2(uv.x * aspect(), uv.y) - tunnelCentre();
    float r = length(p) + 1e-4;
    float a = atan(p.x, p.y);
    float z = 0.45 / r;                                   // depth
    const float V = 3.2;                                  // depth units per second
    float age = (12.0 - z) / V;
    float turn = fx.z < 0.5 ? 1.0 : -1.0;                 // each song turns its own way ...
    float twist = 0.03 + 0.09 * fract(fx.z * 7.0);        // ... with its own twist down the tunnel
    float spin = turn * (t * (0.05 + 0.05 * level()) + 0.3 * sin(t * 0.11)) + z * twist * sin(t * 0.17 + fx.w * 6.0);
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
    float R = 0.17 + 0.05 * level() + 0.025 * sin(t * 0.7) + 0.11 * bandAt(x) * (0.5 + 0.8 * show.y)
            + 0.05 * kickEnv() + 0.02 * snareEnv();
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


// ---------------------------------------------------------------- scope: the sound itself as a line of light
// One trace in the strip's colours; with a truss strip, a second trace in its colours above.
float scopeAmp() { return 0.10 + 0.08 * level() + 0.06 * kickEnv(); }
vec3 scopeTrace(vec2 uv, float y0, float thick, bool top) {
    float x = uv.x;
    float e = 1.0 / 256.0;
    float env = smoothstep(0.0, 0.08, x) * smoothstep(0.0, 0.08, 1.0 - x);     // pinned at the edges
    float amp = scopeAmp() * env;
    float y = y0 + wave(x) * amp;
    float slope = (wave(x + e) - wave(x - e)) * amp / (2.0 * e) / aspect();
    float d = (uv.y - y) / sqrt(1.0 + slope * slope) / thick;
    vec3 c = top ? ledTop(x) : ledSoft(x, 0.01);
    c += keyCol.rgb * 0.03;                                // the line never quite disappears
    return c * exp(-d * d);
}
vec3 scopeLines(vec2 uv, float thick) {
    if (show.w > 0.5) return scopeTrace(uv, 0.38, thick, false) + scopeTrace(uv, 0.64, thick, true);
    return scopeTrace(uv, 0.5, thick, false);
}

// ---------------------------------------------------------------- burst: every kick and snare throws sparks
// Each of the last four kicks and snares is a burst that ages on its own; its sparks take the
// colour the strip had at that spot when the hit landed.
vec3 burstOne(vec2 p, float age, float seed, float n, float power) {
    if (age > 2.2) return vec3(0.0);
    float A = aspect();
    vec2 o = vec2(A * (0.5 + (hash12(vec2(seed, 1.7)) - 0.5) * 0.7 + 0.12 * fx.x), 0.42 + 0.28 * hash12(vec2(seed, 9.1)));
    float reach = power * (1.0 - exp(-age * 3.2)) / 3.2 * 3.0;
    if (length(p - o) > reach * 1.25 + 0.08) return vec3(0.0);
    vec3 col = vec3(0.0);
    float fade = exp(-age * 2.0);
    for (float i = 0.0; i < n; i++) {
        float h1 = hash12(vec2(seed * 37.0 + i, 3.3));
        float h2 = hash12(vec2(seed * 53.0 + i, 7.7));
        float ang = (i + h1) / n * 2.0 * PI;
        vec2 q = o + vec2(sin(ang), cos(ang)) * reach * (0.45 + 0.55 * h2);
        q.y -= 0.16 * age * age;                              // sparks fall
        float size = (0.006 + 0.007 * h2) * (1.0 + 0.8 * age);
        vec2 dq = p - q;
        float g = exp(-dot(dq, dq) / (size * size));
        if (g < 0.002) continue;
        vec3 c = histAt(h1, age);
        c = max(c, mix(keyCol.rgb, accCol.rgb, h2) * 0.35);   // a dark strip still throws the palette's colours
        col += c * g * (0.7 + 0.3 * sin(tm.x * 30.0 + i * 5.0));
    }
    return col * fade * power * 5.0;
}
vec3 bursts(vec2 uv) {
    vec2 p = vec2(uv.x * aspect(), uv.y);
    vec3 c = vec3(0.0);
    for (int k = 0; k < 4; k++) {
        c += burstOne(p, kicks[k], kseed[k], 18.0, 0.36 + 0.16 * level());
        c += burstOne(p, snares[k], sseed[k] + 0.37, 11.0, 0.22 + 0.08 * level());
    }
    return c;
}
