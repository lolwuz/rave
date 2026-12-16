// Stage haze. A faceted kinetic sculpture hangs in a cathedral of
// moving light. Two tilted LED wings enclose a reflective thrust stage.
const float RIG_FLOOR = 0.235;

// Project both the lights and their housings onto the same brushed floor.
vec2 rigPoint(vec2 uv, float ground) {
    vec2 p = vec2((uv.x - 0.5) * aspect(), uv.y - ground);
    if (p.y < 0.0) {
        float grain = vnoise(vec2(38.0 * p.x, 410.0 * p.y + tm.x * 0.38)) - 0.5;
        p.x += grain * (0.008 - 0.14 * p.y);
        p.y = -p.y * (2.18 + grain * 0.70);
    }
    return p;
}
float rigMirror(vec2 uv, float ground) {
    if (uv.y >= ground) return 1.0;
    float glint = hash12(floor(uv * vec2(108.0, 770.0)));
    return (0.14 + glint * 0.37) * exp((uv.y - ground) * 5.2);
}
float rigPower() {
    return smoothstep(0.19, 0.98, level() + 0.14 * song.y + 0.36 * song.z + 0.46 * cue.x);
}
float rigBridge(float x) {
    return 0.685 - 0.17 * x + 0.053 * sin(PI * x) - 0.052 * song.z * (1.0 - x)
         + 0.032 * cos(barPhase() * 0.25 + 6.28 * fx.z) * (1.0 - 2.0 * x);
}
float rigSteps(float x) {
    return 0.013 + 0.015 * clamp(6.0 - floor(x * 13.0), 0.0, 5.0);
}
float rigHeight() {
    return 0.344 + 0.038 * sin(barPhase() * 0.25) + 0.074 * song.z + 0.019 * thump();
}

// Explicit LOD keeps the moving-head loop legal on Direct3D.
vec3 rigTruss(float x) {
    float u = clamp(x * nLeds(), 0.5, nLeds() - 0.5) / 256.0;
    return lin(textureLod(dataTex, vec2(u, show.w > 0.5 ? 0.375 : 0.125), 0.0).rgb);
}
vec3 rigLight(vec2 uv) {
    vec2 p = rigPoint(uv, RIG_FLOOR);
    float halfW = min(1.13, 0.5 * aspect());
    float x = abs(p.x) / halfW;
    float ph = barPhase();
    float drive = rigPower();
    float swing = mix(sin(tm.x * 0.39), sin(ph * 0.25 + 6.28 * fx.z), cue.z);
    vec2 drift = p * vec2(3.1, 5.4) + vec2(0.10, -0.22) * tm.x;
    float cloud = fbm(drift + 0.67 * vnoise(drift.yx * 0.72));
    float haze = (0.084 + 2.46 * cloud * cloud) * (1.0 + 0.24 * sign(p.x) * fx.x);
    vec3 fill = lamp(avg.rgb, fillCol.rgb) + fillCol.rgb * music() * 0.19;
    vec3 key = lamp(ledSoft(0.5, 0.07), keyCol.rgb) + keyCol.rgb * music() * 0.27;
    vec2 q = p - vec2(0.0, rigHeight());
    float r = length(q);
    float a = atan(q.x, q.y + 0.0001);
    // Rotating shutters behind the crystal. A narrow central shaft
    // catches the haze between the sculpture and the runway.
    float aperture = 0.5 + 0.5 * cos(a * 24.0 + 2.6 * sin(4.0 * a + ph * 0.5) + ph);
    float ray = pow(aperture, 7.0) * (0.19 + 0.81 * pow(abs(cos(a * 3.0 - ph * 0.25)), 2.0));
    vec3 c = mix(fill, key, smoothstep(-0.2, 0.2, q.y))
           * exp(-4.3 * r) * (0.19 + (0.75 + 0.85 * note() + 1.65 * thump()) * ray);
    c += key * bell(p.x, 0.03 + 0.2 * abs(q.y)) * (0.25 + song.z * 0.56 + 0.36 * strike());
    c += fill * bell(r - 0.18, 0.105) * (0.13 + 0.29 * thump() + 0.35 * cue.x);

    // Every head has a physical pivot on the curved bridge. Two banks
    // cross under the arch and peel apart at different rates.
    int count = upTo(12);
    for (int j = 0; j < count; ++j) {
        float s = j < 6 ? -1.0 : 1.0;
        float u = (mod(float(j), 6.0) + 0.5) / 6.0;
        float start = s * u * halfW;
        float h = rigBridge(u) - p.y;
        bool wide = (j % 2 == 0);
        float pan = wide ? 0.49 * swing : -0.46 * sin(ph * 0.5 + 2.3 * u);
        float lean = 0.094 * (s < 0.0 ? fx2.x : fx2.y);
        float aim = s * (pan - 0.57 * u + (u - 0.45) * cue.x + (wide ? 0.06 : -0.10) * note()) + lean;
        aim = mix(aim, -start / max(0.11, rigBridge(u) - rigHeight() + 0.085), song.z);
        float width = 0.0048 + max(0.0, h) * (wide ? 0.064 + 0.037 * audio.y : 0.016 + 0.018 * snapLight());
        float dx = (p.x - start - h * aim) / width;
        float focus = 0.78 + 0.22 * cos(dx * 7.0 - ph);
        float beam = focus * bell(dx, 1.0) + 0.14 * bell(dx, 2.9);
        float chase = 0.5 + 0.5 * cos(ph - u * 6.8);
        float on = wide ? 0.35 + 0.42 * drive + 0.59 * thump() : 0.18 + 0.74 * drive + 0.83 * snapLight();
        on += 0.72 * strike() * (1.0 - chase);
        vec3 hue = wide ? fillCol.rgb : accCol.rgb;
        vec3 bulb = lamp(rigTruss(0.5 + start / aspect()), hue) + hue * music() * 0.25;
        c += bulb * beam * on * (0.23 + chase + 0.53 * cue.x)
           * exp(-max(h, 0.0) * 2.0) * smoothstep(-0.006, 0.003, h);
        c += bulb * bell(h, 0.015) * bell(p.x - start, 0.048) * (0.44 + on);
    }
    // A mirrored pair of floor scanners. Separate pencil-thin fan lines
    // and softly scattered light to keep the negative space between them.
    for (int j = 0; j < 2; ++j) {
        vec2 v = vec2((j == 0 ? p.x : -p.x) + halfW * 0.84, p.y - 0.035);
        float pitch = 0.24 + 0.17 * swing + 0.21 * song.z + 0.12 * snapLight();
        float lane = (atan(v.y, v.x) - pitch) / (0.022 + 0.047 * drive + 0.039 * thump());
        float blade = bell(fract(lane + 0.5) - 0.5, 0.056);
        float scan = (0.068 + blade) * (1.0 - smoothstep(2.1, 3.1, abs(lane))) * exp(-length(v));
        c += music() * mix(accCol.rgb, vec3(1.0), 0.20) * scan
           * (0.28 + 0.54 * drive + 0.76 * snapLight() + cue.x);
    }
    c *= haze * smoothstep(rigSteps(x) - 0.002, rigSteps(x) + 0.008, p.y);
    c += ledSoft(uv.x, 0.024) * bell(p.y, 0.064) * (0.12 + 0.10 * haze);
    return c * rigMirror(uv, RIG_FLOOR);
}

// Intersect the four pairs of opposing planes of an octahedron. The
// three unsigned local coordinates on each face are its barycentric
// coordinates, so the inset LED triangles meet exactly at every edge.
vec3 rigCrystal(vec2 p, vec3 behind, vec3 key, vec3 fill, float mirror) {
    float ph = barPhase();
    vec2 size = vec2(0.188, 0.214) * min(1.0, aspect() * 1.24)
              * (0.90 + 0.16 * thump() + 0.12 * cue.x - 0.084 * song.z);
    vec2 q = (p - vec2(0.0, rigHeight())) / size;
    if (dot(q, q) > 1.1) return behind;

    float yaw = 0.1875 * ph + 0.14 * tm.x + fx.z * 6.28;
    float tilt = 0.29 * sin(0.125 * ph + 0.21 * tm.x) + 0.11 * note();
    vec3 right = vec3(cos(yaw), 0.0, sin(yaw));
    vec3 up = vec3(-sin(tilt) * sin(yaw), cos(tilt), sin(tilt) * cos(yaw));
    vec3 v = cross(right, up);
    vec3 o = q.x * right + q.y * up;
    float lo = -2.0, hi = 2.0;
    for (int j = 0; j < 4; ++j) {
        vec3 n = vec3(j < 2 ? -1.0 : 1.0, j % 2 == 0 ? -1.0 : 1.0, 1.0);
        float b = dot(n, v);
        float a = dot(n, o) * (b < 0.0 ? -1.0 : 1.0);
        float inv = 1.0 / max(0.0001, abs(b));
        lo = max(lo, (-1.0 - a) * inv);
        hi = min(hi, (1.0 - a) * inv);
    }
    float aa = 1.0 / (size.x * res.y);
    if (hi < lo - aa) return behind;
    vec3 local = o + hi * v, n = sign(local);
    vec3 uvw = abs(local);
    float edge = min(uvw.x, min(uvw.y, uvw.z));
    float face = abs(dot(n, v)) * 0.57735;
    float px = min(0.056, aa * 0.75 / max(0.18, face));
    float seam = bell(edge, 0.008 + px);
    float ledLine = bell(edge - 0.038, 0.004 + px * 0.6);
    float slope = uvw.x - uvw.z + 0.58 * local.y;
    float light = 0.5 + 0.5 * sin(3.0 * slope + 1.8 * dot(n, right) + ph);
    float scan = bell(fract(3.0 * edge - ph / PI) - 0.5, 0.17);
    float rings = bell(fract(edge * 18.0) - 0.5, 0.094 + px * 4.0);
    float shimmer = pow(light, 9.0) * (0.4 + 0.6 * face);
    vec3 tint = mix(key, fill, 0.5 + 0.5 * n.x * n.y * n.z);
    vec3 silver = mix(accCol.rgb, vec3(1.0), 0.42) * music();
    vec3 glass = tint * (0.027 + 0.27 * face * face + 0.73 * shimmer)
               + silver * (0.064 + 0.23 * snapLight()) * shimmer;
    glass += tint * rings * (0.22 + 1.5 * scan + thump()) * smoothstep(0.046, 0.065, edge);
    glass += (silver * 0.49 + tint) * (seam + 0.43 * ledLine)
           * (0.76 + 0.38 * light + 0.67 * strike() + 0.96 * cue.x);
    glass += (tint + 0.22 * silver) * bell(edge - 0.325, 0.078) * (0.33 + 1.8 * song.z);
    float cover = smoothstep(-aa, 2.0 * aa, hi - lo);
    return mix(behind, behind * 0.069 + glass * mirror, cover);
}

vec3 rigSharp(vec2 uv, vec3 base) {
    vec2 p = rigPoint(uv, RIG_FLOOR);
    float halfW = min(1.13, 0.5 * aspect());
    float x = abs(p.x) / halfW;
    float aa = 0.94 / res.y;
    float h = p.y - rigBridge(x);
    float ph = barPhase();
    float drive = rigPower();
    vec3 truss = lamp(ledTop(uv.x), fillCol.rgb) + fillCol.rgb * 0.23 * music();
    vec3 foot = lamp(led(uv.x), keyCol.rgb) + keyCol.rgb * 0.21 * music();
    vec3 white = mix(accCol.rgb, vec3(1.0), 0.51) * music();
    float chase = 0.5 + 0.5 * cos(ph * 2.0 - x * 7.2);
    float slot = abs(fract(x * 42.0) - 0.5);
    float lampX = (fract(x * 6.0) - 0.5) * halfW / 6.0;
    float lampY = p.y - rigBridge((floor(x * 6.0) + 0.5) / 6.0);
    float lens = length(vec2(lampX, lampY));
    // Suspended rails, segmented blinders and hot lenses under each rail.
    vec3 c = truss * (bell(h - 0.039, aa + 0.0015) + bell(h - 0.017, aa + 0.001))
           * (0.32 + chase + song.z);
    c += truss * (1.0 - smoothstep(0.28, 0.38, slot)) * bell(h - 0.028, aa + 0.0048)
       * (0.42 + 1.2 * chase + cue.w * snareEnv());
    c += (2.5 * truss + 1.41 * white) * bell(lens, aa + 0.007)
       + truss * (bell(lens, 0.024) * 0.48 + 0.51 * bell(lens - 0.014, aa + 0.001));
    c *= 1.0 - smoothstep(0.986, 1.0, x);

    // Individually tilted banks on either side of the stage. Each has
    // a dark grille, two strip lights and a sliding illuminated end cap.
    float station = (x - 0.16 - p.y * 0.40) * 11.0;
    float idx = floor(station);
    float u = (idx + 0.5) * 0.125;
    float width = abs(fract(station) - 0.5);
    float lip = rigSteps(x);
    float waveOut = bell(x - ages2.z * 1.22 / tscale(), 0.14);
    float sweep = 0.5 + 0.5 * sin(u * 7.3 - ph);
    float head = 0.13 + 0.12 * u + 0.09 * sweep + 0.095 * bandAt(clamp(u, 0.0, 1.0))
               + 0.06 * thump() + 0.05 * note() + 0.07 * cue.x;
    float height = p.y - head - (fract(station) - 0.5) * 0.074;
    float gate = smoothstep(lip, lip + 0.012, p.y) * step(0.0, idx) * step(idx, 7.0);
    float mask = gate * (1.0 - smoothstep(0.0, aa, height));
    float vents = 0.15 + 0.85 * bell(fract(height * 59.0) - 0.5, 0.23);
    float rim = bell(width - 0.30, 0.017 + aa * 7.0);
    float cap = bell(height, 0.002 + aa) * (1.0 - smoothstep(0.29, 0.35, width));
    vec3 slat = mix(truss, foot, mod(idx, 2.0));
    float pulse = 0.42 + 0.58 * sweep + 0.66 * waveOut + 0.52 * drive;
    c += slat * mask * pulse * (0.67 * rim + vents * bell(width, 0.22) * (0.14 + 0.63 * sweep));
    c += (slat + white * (0.16 + 0.64 * snapLight())) * cap * gate * (0.97 + pulse);

    float tread = bell(p.y - lip, aa + 0.0017) + bell(p.y - lip + 0.009, aa + 0.0007) * 0.43;
    c += (foot + white * 0.17) * tread * (1.2 + waveOut + 0.95 * thump());
    float lower = 1.0 - smoothstep(lip - 0.009, lip - 0.003, p.y);
    float course = floor(p.y / 0.015);
    float battens = 1.0 - smoothstep(0.33, 0.47, abs(fract(x * 60.0) - 0.5));
    float ripple = bell(course - ages.x * 17.0 / tscale(), 1.1) * rhythm.y;
    vec3 fascia = mix(foot, truss, clamp(course * 0.25, 0.0, 1.0));
    c += fascia * lower * bell(fract(p.y / 0.015) - 0.5, 0.15) * battens
       * (0.21 + 0.61 * chase + 0.54 * ripple + cue.x);
    c += (foot * 3.2 + vec3(luma(foot))) * bell(fract(uv.x * nLeds()) - 0.5, 0.27)
       * bell(p.y - 0.004, aa + 0.0038);
    float mirror = rigMirror(uv, RIG_FLOOR);
    vec3 scene = rigCrystal(p, base + c * mirror,
                            lamp(led(0.5), keyCol.rgb) + 0.24 * keyCol.rgb * music(),
                            lamp(ledTop(0.5), fillCol.rgb) + 0.29 * fillCol.rgb * music(), mirror);
    if (uv.y < RIG_FLOOR) {
        float z = 1.0 - uv.y / RIG_FLOOR;
        float dist = 1.0 - 1.0 / (1.0 + 2.4 * z);
        float rail = x - 0.122 - z * 0.34;
        float run = bell(dist - ages.x * 1.73 / tscale(), 0.11) * rhythm.y;
        float ledge = bell(rail, aa + 0.003) + 0.49 * bell(rail - 0.032, aa + 0.002);
        float panel = bell(fract(dist * 16.0) - 0.5, 0.23);
        scene *= 0.49 + 0.51 * smoothstep(0.0, 0.05, rail);
        scene += (foot + white * 0.068) * (ledge + panel * bell(rail - 0.016, 0.013))
               * (0.42 + 0.48 * chase + 1.66 * run);
    }
    return scene;
}

// Sparks. A line of nine pots beneath a canopy of aerial shells. Kick
// pairs fire from the floor. Snares break overhead, with the brightest,
// longest-lived volley reserved for the drop.
const float PYRO_FLOOR = 0.148;

// Look up a particle in launch-velocity space instead of testing every
// spark against every pixel. Undo gravity and drag first. Then the initial
// direction chooses a sector and the speed chooses a star within it.
vec3 pyroVolley(vec2 p, float age, float seed, bool aerial, bool finale) {
    if (age >= 1.65 || age < 0.0) return vec3(0.0);
    float bank = 1.0 + floor(4.0 * hash12(vec2(seed, 13.1)));
    float spot = 0.5 + (aerial ? 0.53 * (hash12(vec2(seed, 4.8)) - 0.5) : bank / 9.0);
    if (finale) spot = 0.5;
    float height = aerial ? 0.41 + 0.18 * hash12(vec2(seed, 6.5)) : 0.022;
    if (finale) height = 0.44;
    vec2 q = vec2(aerial ? p.x : abs(p.x), p.y) - vec2((spot - 0.5) * aspect(), height);
    float pull = aerial ? 0.21 : 0.69;
    float span = finale ? 0.59 : (aerial ? 0.31 : 1.13);
    float speed = aerial ? 3.6 : 1.85;
    float radius = span * (1.0 - exp(-speed * age));
    q.y += pull * age * age;
    float r = length(q);
    if (r > radius + 0.065) return vec3(0.0);
    float angle = atan(q.x, q.y + 0.00001);
    float halfFan = aerial ? PI : 0.44;
    if (!aerial) angle += 0.09 * bank;
    float u = 0.5 + 0.5 * angle / halfFan;
    if (u < 0.0 || u > 1.0) return vec3(0.0);
    float source = (!aerial && p.x < 0.0) ? 1.0 - spot : spot;
    float row = hist.x - min(age, (hist.y - 3.0) / hist.z) * hist.z;
    vec2 coord = vec2(clamp(source * nLeds(), 0.5, nLeds() - 0.5) / 256.0, (row + 0.5) / hist.y);
    vec3 dye = lin(textureLod(histTex, coord, 0.0).rgb);
    vec3 tint = aerial ? accCol.rgb : mix(keyCol.rgb, fillCol.rgb, bank * 0.24);
    vec3 colour = lamp(dye, tint) + 0.37 * tint;
    vec3 heat = mix(colour, vec3(1.0, 0.71, 0.34), aerial ? 0.15 : 0.42);
    float count = finale ? 100.0 : (aerial ? 64.0 : 29.0);
    float sector = u * count;
    float width = 0.00123 + 0.53 / res.w;
    float sparks = 0.0;
    float glow = 0.0;
    float stars = 0.0;
    // Five strata of speeds produce a dense core and faster outer stars.
    // The stroke behind each head shortens as the star coasts to its apex.
    for (int j = 0; j < 5; ++j) {
        float i = float(j);
        float v = sector + i * 0.37;
        float h = hash12(vec2(floor(v) + seed * 177.0, 13.7 * i + seed));
        float a = fract(h * 73.47);
        float across = (fract(v) - 0.2 - 0.6 * a) * r * (2.0 * halfFan / count);
        // A sparse inner crown and a broken ring of longer outer trails.
        float s = 0.26 + (i + h) * 0.148;
        float along = radius * s - r;
        float trail = width + span * speed * s * exp(-age * speed) * (0.016 + 0.034 * h);
        float body = bell(along, along > 0.0 ? trail : width);
        float twinkle = 0.78 + 0.22 * cue.w * sin(38.0 * age + 57.0 * h);
        float filament = body * bell(across, width * (0.61 + 0.39 * a));
        float intensity = (0.09 + 1.42 * s) * twinkle * (0.14 + 0.86 * smoothstep(0.04, 0.47, a));
        sparks += filament * intensity;
        stars += filament * intensity * bell(along, width * 1.24);
        glow += body * bell(across, width * 2.7) * 0.16 * intensity;
    }
    float burn = (1.0 - smoothstep(0.68, 1.65, age)) * exp(-age * 1.14);
    float flash = bell(r, 0.037 + age * 0.23) * exp(-age * 9.5);
    float density = 0.22 + 0.78 * smoothstep(0.02, aerial ? 0.135 : 0.23, r);
    if (!aerial) density *= 1.0 - smoothstep(0.77, 1.0, abs(u * 2.0 - 1.0));
    vec3 c = mix(heat, colour, min(1.0, age * 1.25)) * (2.75 * sparks + glow) * density;
    c += vec3(1.0, 0.85, 0.59) * (stars * density * (0.44 + 0.61 * cue.w) + flash * cue.w);
    // With sharp flashes disabled, let the stars separate before they
    // catch light. A soft bloom can still follow the music's arrival.
    c *= mix(smoothstep(0.0, 0.19, age), 1.0, cue.w);
    return c * burn * (finale ? 1.35 : 1.0);
}

vec3 pyroLight(vec2 uv) {
    vec2 p = rigPoint(uv, PYRO_FLOOR);
    float x = 2.0 * abs(p.x) / aspect();
    float h = p.y;
    float drive = rigPower();
    float fog = fbm(p * vec2(3.6, 5.3) + vec2(-0.09, -0.31) * tm.x);
    float smoke = 0.15 + 2.8 * fog * fog;
    vec3 foot = lamp(ledSoft(uv.x, 0.028), keyCol.rgb);
    vec3 tint = mix(keyCol.rgb, fillCol.rgb, x);
    vec3 sky = (foot + tint * music() * 0.27) * smoke * exp(-h * 4.7) * (0.17 + drive * 0.27);
    // A row of fans backlights the smoke left by each launch.
    float dx = (fract(uv.x * 9.0) - 0.5) * aspect() / 9.0;
    float w = 0.009 + (0.09 + 0.11 * note()) * h;
    float run = 0.5 + 0.5 * cos(x * 8.0 - barPhase());
    sky += (foot + 0.17 * tint * music()) * smoke * bell(dx, w)
         * exp(-h * 6.5) * (0.22 + run + drive + cue.x + 0.74 * strike());
    float shine = bell(h - 0.015, 0.038) + 0.14 * bell(h, 0.18);
    sky += foot * shine * (0.24 + 0.52 * kickEnv());
    vec3 sparks = vec3(0.0);
    if (music() > 0.001) {
        int n = upTo(4);
        for (int j = 0; j < n; ++j) {
            sparks += pyroVolley(p, kicks[j], kseed[j], false, false);
            sparks += pyroVolley(p, snares[j], sseed[j] + 0.41, true, false);
        }
        sparks *= (0.27 + 0.81 * drive) * (1.0 - 0.52 * song.z);
        sparks += pyroVolley(p, ages.z, 7.0 + fx.z, true, true);
        sparks *= music() * (0.56 + 0.44 * cue.w);
    }
    // Hot streaks leave embers that cool and fall between frames.
    vec3 old = texture(prevTex, fbUV(uv + vec2(0.0, 0.13 * tm.y))).rgb;
    vec3 scene = (sky + sparks) * rigMirror(uv, PYRO_FLOOR);
    if (uv.y > PYRO_FLOOR + 0.018)
        scene = max(scene, old * exp(-tm.y * 11.8) * (1.0 - cue.y * 0.33));
    return min(scene, vec3(8.0));
}

vec3 pyroSharp(vec2 uv, vec3 base) {
    vec2 p = rigPoint(uv, PYRO_FLOOR);
    float u = 0.5 + p.x / aspect();
    float pot = floor(u * 9.0);
    float f = abs(pot - 4.0) * 0.25;
    float x = (fract(u * 9.0) - 0.5) * aspect() / 9.0;
    float y = p.y - 0.022;
    float aa = 1.0 / res.y;
    float ph = barPhase();
    float drive = rigPower();
    float chase = 0.5 + 0.5 * cos(2.0 * ph - 5.5 * f);
    float surge = bell(f - ages.x * 2.2 / tscale(), 0.30) * rhythm.y;
    // Light the matching row of jets on ignition. Rising stars have
    // a travel time, so the launch has to read on the ground first.
    float ignition = mix(thump(), snapLight(), f) + 0.48 * note() * chase;
    float lift = 0.21 + 0.40 * drive + 0.30 * chase + 0.54 * surge + 0.75 * cue.x + 0.77 * ignition;
    vec3 metal = lamp(led((pot + 0.5) / 9.0), mix(keyCol.rgb, accCol.rgb, f));
    vec3 heat = mix(metal, vec3(1.0, 0.67, 0.27), 0.34 * music());
    vec3 c = heat * lift * (2.9 * bell(length(vec2(x, y)), aa + 0.009)
           + bell(y, aa + 0.0018) * bell(x, 0.067));
    // Slender pilot fountains remain between hits. Recover time of flight
    // from height so the upward trails slow naturally near the top.
    if (y > 0.0) {
        float top = 0.18 + 0.18 * f + 0.30 * song.z + 0.15 * ignition;
        float t = 1.0 - sqrt(max(0.0, 1.0 - y / top));
        float spread = 0.004 + (0.12 + 0.064 * ignition) * t;
        float a = x / spread;
        float jet = floor(a * 11.0);
        float h = hash12(vec2(pot, jet + 13.7));
        float head = fract((t - tm.x * 1.3) * 11.0 + h * 33.3);
        float gap = fract(a * 11.0) - 0.20 - h * 0.60;
        float streak = bell(gap, 0.19 + aa / spread) * bell(head - 0.5, 0.16);
        float end = min(top, 0.041 + top * (0.24 + 0.76 * h) * lift);
        float gate = (1.0 - smoothstep(0.44 * end, end, y)) * bell(a, 0.84);
        c += (heat + music() * vec3(0.23, 0.19, 0.12)) * gate * lift * (0.21 + 3.3 * streak);
    }
    // Fine drifting embers catch the light over the pots between bursts.
    // Offset columns so adjacent sparks rise at different speeds.
    vec2 grid = vec2(p.x * 29.0, p.y * 19.0);
    float wind = hash12(vec2(floor(grid.x), fx.z + 12.0));
    grid.y -= tm.x * (0.9 + 1.75 * wind);
    float seed = hash12(floor(grid));
    vec2 q = fract(grid) - vec2(0.23 + 0.54 * seed, 0.22 + 0.56 * fract(seed * 31.7));
    q.x += 0.13 * sin(9.0 * p.y + wind * 23.0 + tm.x * 1.5);
    float glint = bell(q.x, 0.023 + aa * 17.0) * bell(q.y, 0.049 + aa * 14.0);
    float light = (0.23 + 0.30 * drive + 0.65 * hatEnv() + song.z) * music();
    c += mix(heat, accCol.rgb, 0.42) * glint * smoothstep(0.34, 0.89, seed)
       * light * exp(-p.y * 1.17);
    // A double row of chase lamps marks the stage lip.
    vec3 rail = lamp(led(u), keyCol.rgb);
    float bulb = bell(fract(u * nLeds()) - 0.5, 0.25);
    c += rail * (0.24 + 0.67 * chase + surge) * (bell(y + 0.018, aa + 0.0014)
       + 2.3 * bulb * bell(y + 0.011, aa + 0.0032));
    return base + c * rigMirror(uv, PYRO_FLOOR);
}
