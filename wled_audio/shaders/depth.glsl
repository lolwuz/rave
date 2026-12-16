// Tunnel. A moving camera under a steel barrel vault. All surfaces use
// the same ray, including the reflection in the floor. Camera space is
// measured in tunnel radii, with +z along the track.
float driveRig() {
    return smoothstep(0.18, 1.0, level() + 0.13 * song.y + 0.36 * cue.x);
}
float driveTravel() {
    // The carriage keeps moving through quiet passages. Speed up on the
    // front of each beat without jumping backwards when a build ends.
    return 0.65 * bpos() + 0.12 * tm.x + 0.056 * sin(2.0 * PI * tm.z);
}
vec4 driveRay(vec2 uv, out vec2 deck) {
    float ph = barPhase() * 0.125 + fx.z * 6.28;
    float sway = (1.0 - 0.86 * song.z) * music();
    float roll = (0.17 * sin(2.0 * ph) + 0.065 * cos(ph)) * sway;
    vec2 p = (uv - 0.5) * vec2(aspect(), 1.0);
    p = mat2(cos(roll), -sin(roll), sin(roll), cos(roll)) * p;
    float lens = 0.61 + 0.068 * song.z - 0.052 * cue.x - 0.014 * thump();
    vec2 eye = vec2(0.23 * sin(ph), 0.082 * cos(2.0 * ph)) * sway - vec2(0.0, 0.10);
    vec2 aim = vec2(0.13 * cos(ph) + 0.07 * fx.x, -0.07 * sin(2.0 * ph)) * sway;
    vec2 ray = p / (lens * min(1.0, aspect() * 1.24)) + aim;
    // The runway ends at the feet of the arches. Reflect the eye across
    // its plane and trace the reflected ray instead of shading twice.
    float z = (0.60 + eye.y) / max(0.0001, -ray.y);
    deck = vec2(eye.x + ray.x * z, z);
    if (abs(deck.x) < 0.724 && z < 22.0) {
        eye.y = -1.20 - eye.y;
        ray.y = -ray.y;
    } else {
        deck = vec2(0.0);
    }
    return vec4(eye, ray);
}

// Far intersection with a cylinder along the track. A reflected eye can
// be outside it, but the wanted surface is still the far side.
float driveDepth(vec4 ray, float radius) {
    float a = max(dot(ray.zw, ray.zw), 0.00001);
    float b = dot(ray.xy, ray.zw);
    float c = dot(ray.xy, ray.xy) - radius * radius;
    return (sqrt(max(0.0, b * b - a * c)) - b) / a;
}

vec3 driveLight(vec2 uv) {
    vec2 deck;
    vec4 ray = driveRay(uv, deck);
    float t = driveTravel();
    float rig = driveRig();
    float ph = barPhase();
    float farZ = driveDepth(ray, 1.14);
    float r = length(ray.zw);
    float a = atan(ray.z, ray.w + 0.00001);
    float spin = 0.5 + 0.5 * sin(a * 3.0 - ph * 0.5);
    vec3 hue = mix(keyCol.rgb, fillCol.rgb, spin);
    vec3 glow = lamp(avg.rgb, hue) + hue * music() * 0.21;
    vec3 flare = mix(accCol.rgb, vec3(1.0), 0.38) * music();
    vec2 smoke = ray.zw * 2.8 + vec2(tm.x * 0.13, -tm.x * 0.21);
    float mist = fbm(smoke + vnoise(smoke.yx * 0.76));
    float haze = (0.14 + 2.0 * mist * mist) * (1.0 + 0.2 * fx.x * sign(ray.z));

    // Moving pairs of light curtains crossing the track at fixed bays.
    // Sample the ray at each curtain plane. The front pair passes the
    // camera and disappears while the next rises out of the distance.
    vec3 c = vec3(0.0);
    float tilt = mix(0.48 + 0.33 * sin(ph * 0.5), 1.12, song.z);
    float first = 2.60 - mod(t + 0.08, 2.60);
    for (int j = 0; j < 4; ++j) {
        float z = first + float(j) * 2.60;
        vec2 q = ray.xy + ray.zw * z;
        float fall = smoothstep(0.20, 0.87, z) * exp(-0.2 * z) * smoothstep(0.0, 0.16, farZ - z);
        fall *= smoothstep(-0.63, -0.45, q.y) * (1.0 - smoothstep(0.48, 0.53, q.y));
        float aim = 0.77 - (0.52 - q.y) * tilt;
        float width = 0.018 + max(0.0, 0.52 - q.y) * (0.065 + 0.048 * note());
        float d = abs(abs(q.x) - abs(aim));
        float shaft = bell(d, width) + 0.28 * bell(d, width * 2.45);
        float split = bell(d - width * 1.48, width * 0.24);
        c += (glow * shaft + flare * split * (0.16 + 0.46 * snapLight())) * fall;
    }
    c *= haze * (0.32 + 0.52 * rig + 0.66 * note() + 0.48 * song.z + cue.x);
    // Pinpoint at the far exit, with rays cut out by the rotating iris.
    float blades = pow(max(0.0, cos(12.0 * a + ph + 1.8 * sin(3.0 * a))), 7.0);
    float aperture = 0.092 - 0.052 * song.z + 0.032 * thump() + 0.045 * cue.x;
    c += glow * haze * ((0.29 + 0.29 * blades) * exp(-r * 3.1)
       + bell(r - aperture, 0.058) * (0.57 + 0.48 * strike()));
    c += flare * (bell(r, 0.038) + bell(ray.w, 0.006) * bell(ray.z, 0.24) * 0.33)
       * (0.67 + 0.61 * song.z + 1.42 * cue.x + 0.33 * thump());
    // Points rushing past the eye, streaked along the projection of the track.
    float slot = a * (90.0 / PI);
    float seed = hash12(vec2(mod(floor(slot), 180.0), fx.z + 4.7));
    float passing = fract((1.0 / max(0.08, r) + t * 1.55) * 0.32 + seed * 12.0);
    float spark = bell(fract(slot) - 0.5, 0.072) * bell(passing - 0.54, 0.065 + 0.08 * rig);
    c += flare * spark * smoothstep(0.61, 0.86, seed) * smoothstep(0.09, 0.31, r)
       * (0.06 + 0.36 * rig + snapLight() + 0.63 * song.z + cue.x);
    return c;
}

vec3 driveSharp(vec2 uv, vec3 base) {
    vec2 deck;
    vec4 ray = driveRay(uv, deck);
    float travel = driveTravel();
    float ph = barPhase();
    float rig = driveRig();
    float inner = driveDepth(ray, 0.94);
    float outer = driveDepth(ray, 1.14);
    // Each bay begins with a deep steel arch. After the ray enters its
    // possible reach it can hit the bore, front face, or wall beyond it.
    float bay = floor((inner + travel - 0.16) / 1.30) + 1.0;
    float plane = 1.30 * bay - travel;
    float z = min(outer, max(inner, plane));
    vec2 q = ray.xy + z * ray.zw;
    float a = atan(abs(q.x), q.y + 0.00001);
    float pos = 0.5 + 0.47 * q.x / max(length(q), 0.01);
    float px = clamp(1.7 * z / res.y, 0.001, 0.03);
    float dz = clamp(px * z, 0.002, 0.07);
    // At speed a frame can span several narrow slats or ties. Blend
    // towards their average exposure before they flicker or reverse.
    float speed = 0.12 + (0.65 + 0.352 * cos(tm.z * 2.0 * PI)) * tm.w / 60.0;
    float footprint = max(speed * tm.y, dz);
    float ahead = z + travel;
    float sweep = 0.5 + 0.5 * cos(3.0 * a + 0.5 * PI * bay - ph);
    float waveOut = bell(length(ray.zw) - 2.9 * ages.x / tscale(), 0.17) * rhythm.y * music();
    float gate = mix(0.40, 0.90, rig) + 0.33 * sweep + 0.7 * waveOut + cue.x;
    gate /= 1.0 + 0.21 * max(0.0, gate - 1.30);
    float band = bandAt(clamp(a * 0.45, 0.0, 1.0));
    vec3 key = mix(keyCol.rgb, fillCol.rgb, 0.5 - 0.5 * cos(a * 3.0));
    vec3 history = lamp(histAt(pos, min(2.5, z * 0.18 * tscale())), key);
    vec3 rail = history + key * music() * 0.26;
    vec3 white = mix(accCol.rgb, vec3(1.0), 0.46) * music();
    vec3 steel = 0.24 * rail + vec3(0.16 * luma(history) + 0.19 * music());
    vec3 c;
    if (plane < outer) {
        // A stepped face, chamfer, and shadowed inner barrel. Interleaved
        // sockets and bolted clamps interrupt the arcs of recessed LEDs.
        float face = (length(q) - 0.94) / 0.20;
        float side = max(0.0, inner - plane) / 0.16;
        float h = face - side;
        float arc = a * 4.0 / PI;
        float cell = abs(fract(arc) - 0.5);
        float clampMask = smoothstep(0.32, 0.38, cell);
        float shell = 0.022 + 0.10 * bell(h - 0.27, 0.19) + 0.12 * bell(h + 0.62, 0.28);
        shell += 0.57 * bell(h - 0.065, 0.031 + 3.0 * px) + 0.23 * bell(h - 0.88, 0.033 + px);
        float bevel = bell(cell - 0.37, 0.009 + px) * (0.21 + 0.38 * sweep);
        float bolt = bell(h - 0.49, 0.092) * bell(cell - 0.439, 0.016 + px);
        c = steel * (shell * (1.0 - 0.51 * clampMask) + bevel + bolt * 0.42);
        float light = bell(h - 0.48, 0.122 + px) + 0.37 * bell(h + 0.46, 0.076 + 2.0 * dz);
        float trim = bell(h - 0.69, 0.026 + 3.0 * px);
        float tiles = smoothstep(0.068, 0.19, abs(fract(arc * 14.0) - 0.5));
        tiles = mix(tiles, 0.82, smoothstep(0.006, 0.021, px));
        float chase = 0.5 + 0.5 * cos(2.0 * ph - PI * floor(arc) + 0.5 * PI * bay);
        float on = 0.16 + 0.74 * chase + 0.31 * band + 0.42 * snapLight();
        on *= 1.0 - song.z * smoothstep(0.24, 1.82, a);
        c += (rail * light * tiles * 1.66 + white * (trim * 0.45 + light * 0.16))
           * gate * on * (1.0 - clampMask);
        float node = bell(cell - 0.5, 0.036 + px) * bell(h - 0.18, 0.14 + 2.0 * px);
        c += white * node * gate * (0.42 + 0.65 * strike() + 0.55 * waveOut);
    } else {
        // Brushed hull panels and louvred service wells. The bays have
        // actual depth behind the arches, visible through the gaps.
        float along = fract(ahead / 1.30);
        float x = abs(fract(a * 6.0 / PI) - 0.5);
        float edge = min(0.5 - x, min(along - 0.13, 1.0 - along));
        float panel = smoothstep(0.0, 0.035, edge);
        float groove = bell(edge - 0.041, 0.009 + px);
        float shade = 0.033 + 0.17 * bell(x - 0.23, 0.13) + 0.015 * sin(a * 237.0);
        float slots = smoothstep(0.01, 0.19, abs(fract(along * 14.0) - 0.5));
        slots = mix(slots, 0.80, smoothstep(0.026, 0.068, footprint));
        float vent = (1.0 - smoothstep(0.16, 0.19, x)) * bell(along - 0.62, 0.21);
        c = steel * (shade * panel + 0.26 * groove) * (1.0 - vent * slots);
        c += rail * vent * (1.0 - slots) * (0.20 + 0.58 * note() + 0.45 * band);
        float strip = bell(x - 0.34, 0.022 + px) * bell(along - 0.61, 0.25);
        float frame = bell(along - 0.86, 0.008 + dz) * panel;
        c += rail * (strip * (0.43 + sweep + 0.42 * thump()) + 0.28 * frame) * gate;
    }
    // A second radius carries a pair of free-standing power conduits.
    // Their round surface slides past the cladding at a different speed.
    vec2 rel = ray.xy - vec2(q.x < 0.0 ? -0.806 : 0.806, -0.135);
    float inv = inversesqrt(max(dot(ray.zw, ray.zw), 0.00001));
    float d = (rel.x * ray.w - rel.y * ray.z) * inv;
    float pipe = -dot(rel, ray.zw) * inv * inv - sqrt(max(0.0, 0.0036 - d*d)) * inv;
    if (pipe > deck.y && pipe < z && abs(d) < 0.06) {
        float roundness = d / 0.06;
        float joint = abs(fract((pipe + travel) / 0.65) - 0.5);
        float stripe = bell(roundness, 0.20 + 2.5 * px) + 0.32 * bell(abs(roundness) - 0.55, 0.064 + px);
        float pulse = bell(fract((pipe + travel) / 2.6 + 0.5 * bpos()) - 0.5, 0.16);
        vec3 cable = lamp(led(pos), fillCol.rgb) + fillCol.rgb * music() * 0.21;
        c = steel * (0.11 + 0.43 * bell(abs(roundness) - 0.72, 0.11) + 0.35 * bell(joint - 0.42, 0.015));
        c += (cable + white * 0.23) * stripe * (1.0 - smoothstep(0.39, 0.43, joint))
           * (0.54 + 1.15 * pulse + 0.66 * thump() + cue.x);
        z = pipe;
    }
    c = c * (1.0 - smoothstep(4.6, 12.0, z)) + base;
    if (deck.y > 0.0) {
        // The rough black track catches a broken reflection. A pair of
        // continuous guide lights frames the faster centre chevrons.
        float x = abs(deck.x);
        float g = deck.y + travel;
        float grain = hash12(floor(deck * vec2(96.0, 412.0)));
        float panel = smoothstep(0.008, 0.034, abs(fract(g / 0.65) - 0.5));
        float edge = abs(x - 0.51);
        float guide = bell(edge, 0.011 + px) + 0.41 * bell(edge - 0.045, 0.004 + px);
        float tie = bell(fract(g * 8.0) - 0.5, 0.25);
        float ties = bell(x - 0.65, 0.041) * mix(tie, 0.44, smoothstep(0.038, 0.085, footprint));
        float mark = bell(fract((g + x * 0.76) / 0.65) - 0.5, 0.041 + dz);
        mark *= smoothstep(0.075, 0.11, x) * (1.0 - smoothstep(0.31, 0.36, x));
        float run = bell(fract(g / 2.6 + 0.5 * bpos()) - 0.5, 0.20);
        vec3 track = lamp(led(0.5 + 0.65 * deck.x), keyCol.rgb) + keyCol.rgb * music() * 0.23;
        c *= (0.15 + 0.33 * grain) * (0.28 + 0.72 * panel);
        c += steel * panel * (0.07 + 0.34 * bell(edge - 0.025, 0.004 + px));
        c += (track * (guide + 0.68 * ties) + white * (0.24 * guide + mark * (0.09 + 0.7 * run)))
           * (0.39 + 0.48 * rig + 0.56 * thump() + 0.54 * strike() + cue.x)
           * (1.0 - smoothstep(5.5, 12.0, deck.y));
    }
    return c;
}

// Light floor. A glass highway through a wireframe valley. One unit
// above the deck, the eye sees a point on the road at z = -1 / p.y.
const float DECK_HORIZON = 0.507;
vec2 deckPoint(vec2 uv) {
    return vec2((uv.x - 0.5) * aspect(), uv.y - DECK_HORIZON);
}
float deckSun() {
    return (0.157 + 0.021 * level() + 0.012 * audio.x - 0.047 * song.z + 0.032 * cue.x + 0.018 * thump())
         * min(1.0, 1.46 * aspect());
}
float deckSunY() {
    return 0.113 + 0.044 * level() + 0.087 * song.z;
}
float deckTravel() {
    // Roll the track and the beacons past the eye together. Each beat
    // starts with an acceleration, coasting into the following beat.
    return bpos() * 0.875 + tm.x * 0.19 + 0.073 * sin(2.0 * PI * tm.z);
}

vec3 deckLight(vec2 uv) {
    vec2 p = deckPoint(uv);
    float h = abs(p.y);
    float x = abs(p.x);
    float radius = deckSun();
    float r = length(vec2(x, h - deckSunY()));
    vec3 sky = mix(keyCol.rgb, fillCol.rgb, smoothstep(0.0, 0.72, x));
    vec3 colour = lamp(avg.rgb, sky) + sky * 0.47 * music();
    vec3 glint = mix(accCol.rgb, vec3(1.0), 0.25) * music();
    float smoke = fbm(vec2(p.x * 2.7 + tm.x * 0.047, h * 8.0)) + 0.25;
    float aura = 0.46 * exp(-r * 7.0) + 0.14 * bell(r - radius, 0.091);
    vec3 c = colour * (aura + 0.46 * exp(-h * 11.0)) * smoke;
    if (p.y > 0.0) {
        // Backlit streamers lead out of the vanishing point.
        float a = atan(p.x, h);
        float rays = vnoise(vec2(a * 24.0, tm.x * 0.3));
        float mist = vnoise(vec2(x * 6.0 - 0.15 * tm.x, h * 79.0 + fx.z * 41.0));
        c += colour * (0.08 + 0.15 * note() + 0.17 * cue.x) * rays * rays * smoke;
        c += glint * smoothstep(0.51, 0.95, mist) * bell(h - 0.14, 0.125) * (0.06 + 0.10 * snapLight());
        // A pair of scanner banks behind the mountain silhouettes.
        float side = min(0.39, aspect() * 0.31);
        float width = 0.13 + 0.29 * level() + 0.13 * snareEnv();
        float aim = mix(0.31 + 0.49 * sin(barPhase() * 0.25 + fx.z * 6.28), -0.75, song.z);
        float angle = atan(x - side, h) - aim;
        float slit = bell(fract(angle / width * 3.0 + 0.5) - 0.5, 0.082);
        float fan = (1.0 - smoothstep(0.94, 1.09, abs(angle) / width)) * (0.10 + slit);
        vec3 beam = lamp(ledTop(uv.x), accCol.rgb) + glint * 0.13;
        c += beam * fan * (0.31 + 0.78 * level() + 0.6 * cue.x + 0.36 * strike()) * smoke
           * smoothstep(radius - 0.005, radius + 0.02, r);
    } else {
        // Broken sunlight on the polished panels, stretched towards the eye.
        float ripple = vnoise(vec2(p.x * 36.0, h * 295.0 + tm.x * 1.7));
        float pool = bell(p.x + (ripple - 0.5) * h * 0.40, 0.06 + radius * 0.45);
        float streaks = smoothstep(0.41, 0.81, ripple) * bell(h - deckSunY(), radius);
        c += (colour + glint * 0.33) * pool * (ripple + 0.81 * streaks)
           * (0.51 + 0.40 * kickEnv() + 0.24 * note()) * exp(-h * 3.0);
    }
    return c;
}

// The two spectral ridges slide at different rates. Both scroll a
// whole number of terrain repeats before the 4096-beat clock wraps.
vec3 deckRange(vec2 p, float layer, vec3 rock, vec3 sky, float rig) {
    float x = abs(p.x) / min(1.0, aspect() * 0.70);
    float drift = deckTravel() * mix(10.0, 3.0, layer) / 28.0;
    float u = (x - 0.46 * p.y) * mix(8.7, 15.0, layer) - drift;
    float i = floor(u);
    float f = fract(u);
    float seed = 12.0 * fx.z + 4.1 * layer + sign(p.x);
    vec2 peaksAB = vec2(hash12(vec2(mod(i, 128.0), seed)), hash12(vec2(mod(i + 1.0, 128.0), seed)));
    float hills = mix(peaksAB.x, peaksAB.y, f);
    float lift = smoothstep(0.08, 0.59, x);
    float spectrum = bandAt(x * 1.27);
    float height = 0.006 + layer * 0.017 + lift * (0.03 + 0.127 * hills + 0.103 * spectrum
                 + 0.057 * layer + 0.046 * note() * hills + 0.025 * snapLight() * layer);
    float d = p.y - height;
    float aa = 1.36 / res.y;
    float v = 3.0 * p.y / height;
    float grid = min(min(f, 1.0 - f), min(abs(fract(v + f) - 0.5), abs(fract(v) - 0.5)));
    float mesh = bell(grid, 0.012 + aa * 7.0) * smoothstep(0.035, 0.18, height) * (1.0 - layer);
    float slope = exp(min(d, 0.0) * 21.0);
    float facet = abs(peaksAB.x - peaksAB.y) * (0.27 + 0.73 * step(fract(v + 0.5), 1.0 - f));
    float sweep = 0.5 + 0.5 * cos(v + x * 7.0 - barPhase());
    vec3 rockFace = rock * (0.014 + 0.035 * layer + 0.121 * slope + 0.067 * facet
                  + mesh * (0.11 + 0.26 * sweep + 0.31 * thump()));
    float rim = bell(d, aa + 0.0014) + 0.21 * bell(d, 0.015);
    return mix(rockFace, sky, smoothstep(-aa, aa, d)) + rock * rim * (0.44 + 0.51 * rig + snareEnv());
}

// Pairs of raked light towers flanking the highway. Intersect their
// side planes once from the camera, once mirrored beneath the glass.
vec3 deckBeacons(vec2 p, float rig, vec3 bulbs, vec3 white, vec3 c) {
    float x = abs(p.x) / min(1.0, aspect() * 0.79);
    float mirror = p.y < -x / 1.96 ? -1.0 : 1.0;
    float z = (1.96 + 0.26 * mirror) / max(0.002, x - 0.26 * mirror * p.y);
    if (z > 20.0) return c;
    float y = mirror * (1.0 + p.y * z);
    float g = (z + deckTravel()) * 0.5;
    float u = fract(g) - 0.5;
    float head = 1.62 + 0.15 * sin(0.75 * PI * floor(g) - barPhase()) + 0.21 * note() + 0.39 * song.z;
    float aa = min(0.07, 0.001 + z * z * 0.37 / res.y);
    float beam = bell(u, 0.023 + aa) + 0.37 * bell(u - 0.061, 0.008 + aa);
    float bulb = bell(head - y, 0.052 + aa) + 0.43 * bell(head - y - 0.145, 0.022 + aa);
    float trim = smoothstep(0.03, 0.11, y) * (1.0 - smoothstep(head - 0.26, head - 0.21, y));
    float pulse = 0.5 + 0.5 * cos(0.5 * PI * floor(g) - barPhase() * 2.0);
    float mask = 1.0 - smoothstep(0.077 - aa, 0.077 + aa, abs(u - 0.012));
    float fade = 1.0 - smoothstep(9.0, 20.0, z);
    if (mirror < 0.0) {
        fade *= 0.31 * exp(-y * 0.6) * (0.39 + hash12(floor(p * vec2(186.0, 984.0))));
    }
    c *= 1.0 - (1.0 - smoothstep(head + 0.05, head + 0.09, y)) * fade * mask * 0.94;
    float gain = 0.47 + 0.29 * rig + 0.63 * pulse + 0.37 * strike() + 0.63 * cue.x;
    c += fade * gain * (bulbs * beam * trim + white * (0.12 * beam * trim + mask * bulb * (1.0 + snapLight())));
    return c;
}

vec3 deckSharp(vec2 uv, vec3 base) {
    vec2 p = deckPoint(uv);
    float x = abs(p.x);
    float aa = 1.1 / res.y;
    float phase = barPhase();
    float rig = smoothstep(0.15, 1.0, level() + 0.14 * song.y);
    vec3 ice = mix(accCol.rgb, vec3(1.0), 0.30) * music();
    vec3 strip = led(uv.x);
    vec3 guide = lamp(strip, accCol.rgb) + accCol.rgb * music() * 0.26;
    vec3 c = base;
    if (p.y > 0.0) {
        float y = p.y - deckSunY();
        float r = length(vec2(x, y));
        float radius = deckSun();
        float t = clamp(0.5 + 0.5 * y / radius, 0.0, 1.0);
        float disc = 1.0 - smoothstep(radius - aa, radius + aa, r);
        float slat = abs(fract(t * 14.0) - 0.5);
        float opening = 0.105 + 0.53 * t + 0.058 * kickEnv() + 0.027 * note();
        float shutters = 1.0 - smoothstep(opening - 0.04, opening, slat);
        vec3 gradient = mix(fillCol.rgb, keyCol.rgb, smoothstep(0.04, 0.75, t));
        gradient = mix(gradient, accCol.rgb, smoothstep(0.58, 1.0, t));
        vec3 sun = lamp(led(t), gradient) + gradient * music() * (0.45 + 0.30 * rig);
        c += (sun + ice * 0.17 * t) * disc * shutters * (0.69 + 0.24 * beatEnv());
        c += ice * bell(r - radius, 0.0014 + aa) * shutters * 0.88;
        // Segmented outer ring lights on top-end hits and contracts on builds.
        float angle = atan(x, y + 0.00001);
        float arc = smoothstep(0.23, 0.31, fract(6.0 * angle / PI - bpos() * 0.25));
        float orbit = bell(r - radius - 0.025 + 0.014 * song.z, aa + 0.0008);
        c += ice * orbit * arc * (0.055 + 0.29 * song.z + 0.66 * snapLight() + 0.36 * cue.x);
        // A star field above the sun, with the brighter points on hi-hats.
        vec2 g = p * 29.0;
        float star = hash12(floor(g) + fx.z);
        vec2 q = fract(g) - 0.12 - 0.76 * fract(star * vec2(37.0, 51.0));
        c += ice * bell(length(q), 0.032 + aa * 15.0) * smoothstep(0.76, 1.0, star)
           * (0.44 + 0.84 * hatEnv()) * (1.0 - disc);
        vec3 truss = ledTop(uv.x);
        c = deckRange(p, 1.0, lamp(truss, keyCol.rgb) + 0.24 * keyCol.rgb * music(), c, rig);
        c = deckRange(p, 0.0, lamp(truss, fillCol.rgb) + 0.29 * fillCol.rgb * music(), c, rig);
    } else {
        float h = -p.y;
        float z = 1.0 / max(0.035, h);
        float worldX = p.x * z / min(1.0, aspect() * 0.79);
        float lane = worldX * 3.2;
        float row = (z + deckTravel()) * 2.0;
        vec2 g = vec2(lane, row);
        vec2 cell = floor(g) + 0.5;
        vec2 edge = 0.5 - abs(fract(g) - 0.5);
        float fade = smoothstep(0.052, 0.15, h);
        float u = clamp(0.5 + cell.x * 0.077, 0.0, 1.0);
        float side = abs(cell.x);
        float lampAge = max(0.0, h - 0.064) * 2.48 * tscale();
        float bank = 0.5 + 0.5 * cos(phase * 0.5 - side * 0.93);
        vec3 hue = mix(keyCol.rgb, fillCol.rgb, bank);
        vec3 tile = lamp(histAt(u, lampAge), hue) + hue * music() * 0.26;
        // Rows catch the kick from the horizon towards the audience.
        // The snare sweeps the wings, then the lanes converge on a build.
        float rush = bell(h - ages.x * 1.15 / tscale(), 0.069) * rhythm.y;
        float sweep = bell(side - ages2.x * 14.0 / tscale(), 1.45);
        float arrow = bell(fract((cell.y + side + bpos()) * 0.25) - 0.5, 0.15);
        float stripe = bell(side - (1.5 + 3.0 * (1.0 - song.z)), 0.75);
        float flash = (rush + 0.5 * sweep) * (0.54 + 0.46 * cue.w);
        flash += 0.50 * arrow * thump() + 0.46 * stripe * strike() + 0.36 * bank * note();
        float meter = bandAt(clamp(side * 0.14, 0.0, 1.0));
        float on = 0.069 + arrow * (0.16 + 0.59 * rig) + 0.37 * stripe + 0.50 * flash;
        on *= 1.0 - 0.74 * song.z * smoothstep(1.0, 5.0, side);
        on += cue.x * (0.18 + 0.45 * arrow + 0.51 * stripe);
        float rim = min(edge.x, edge.y);
        float inset = smoothstep(0.018, 0.053, rim);
        // As the tile rims converge at the horizon, spread their energy
        // over one pixel to keep distant slanted lines from breaking up.
        float pixel = z * aa * (edge.x < edge.y ? 3.2 + abs(lane) : z * 2.0);
        float width = clamp(pixel * 0.65, 0.019, 0.12);
        float lines = bell(rim - 0.069, width) * (0.019 / width) + 0.15 * bell(rim - 0.069, 0.083);
        float pads = smoothstep(0.064, 0.125, rim);
        float track = abs(worldX);
        float edgeFade = 1.0 - smoothstep(1.64, 2.10, track);
        c *= 1.0 - fade * (1.0 - inset) * 0.58;
        c += tile * fade * on * (pads * (0.12 + 0.31 * meter) + lines * 1.71) * (0.33 + edgeFade * 0.67);
        c += ice * lines * fade * (0.12 * stripe + 0.25 * flash + 0.22 * cue.x);

        // Raised guide rails, luminous kerb and chasing reflectors.
        float d = abs(lane);
        float px = min(0.11, z * aa * 4.0);
        float rail = bell(d - 3.05, 0.038 + px) + 0.38 * bell(d - 2.85, 0.013 + px);
        float kerb = bell(d - 6.09, 0.083 + px) + 0.44 * bell(d - 5.81, 0.029 + px);
        float studs = bell(d - 3.26, 0.078 + px) * bell(fract(row * 0.5) - 0.5, 0.15);
        float run = bell(fract((row + bpos()) * 0.125) - 0.5, 0.17);
        float chase = 0.33 + 0.73 * run + 0.27 * rig + rush + 0.41 * thump() + 0.79 * cue.x;
        c += fade * (guide * (rail * (1.1 + song.z) + 1.48 * kerb)
           + ice * (studs * (1.24 + strike()) + 0.31 * rail + 0.23 * kerb)) * chase;
    }
    c += lamp(strip, keyCol.rgb) * bell(p.y, 0.0025 + aa) * (1.3 + kickEnv());
    c += ice * bell(p.y, 0.007 + aa) * bell(x, 0.152) * (0.79 + 0.53 * thump() + 0.92 * cue.x);
    return deckBeacons(p, rig, guide, ice, c);
}
