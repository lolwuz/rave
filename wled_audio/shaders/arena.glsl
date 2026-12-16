// Arena. Coordinates are in screen heights, relative to the centre of the deck.
// The rig and its reflection share the same projection. Keep the fine LED faces
// in the full-resolution pass and the moving heads in the haze pass.
const float DECK = 0.235;
vec2 stagePoint(vec2 uv) {
    float y = uv.y - DECK;
    float x = (uv.x - 0.5) * aspect();
    if (y < 0.0) {
        // A grazing reflection breaks up in the grain of the floor.
        float ripple = vnoise(vec2(x * 13.0, y * 360.0 + tm.x * 0.75)) - 0.5;
        x += ripple * (0.008 - 0.09 * y);
        y = -y * (1.72 + 0.48 * ripple);
    }
    return vec2(x, y);
}
float reflection(vec2 uv) {
    if (uv.y >= DECK) return 1.0;
    return (0.08 + 0.23 * hash12(floor(uv * vec2(125.0, 620.0)))) * exp((uv.y - DECK) * 5.0);
}
float haloRadius() {
    return (0.181 + 0.038 * level() + 0.014 * kickEnv() + 0.024 * thump() + 0.042 * cue.x - 0.065 * song.z)
           * min(1.0, aspect() * 1.2);
}

vec3 arenaLight(vec2 uv) {
    vec2 p = stagePoint(uv);
    float side = sign(p.x);
    float x = abs(p.x);
    float b = song.z;
    float rig = smoothstep(0.26, 0.95, level() + 0.17 * song.y + 0.50 * cue.x);
    float pan = side * fx.x;
    float phase = barPhase();
    float swing = sin(phase * 0.25 + 6.28 * fx.z);
    float fan = 0.24 + 0.49 * rig + 0.28 * thump() + 0.26 * cue.x;
    // Alternate banks answer the melody. The beat opens the floor
    // fixtures, the backbeat splits the overhead beams in opposition.
    float call = cos(phase * 2.0 + fx.z * PI);
    float flare = strike();
    float smoke = fbm(p * vec2(3.2, 4.9) + vec2(tm.x * 0.085, -tm.x * 0.21));
    float haze = (0.18 + 1.65 * smoke * smoke) * (1.0 + 0.22 * pan);
    float radius = haloRadius();
    float r = length(p - vec2(0.0, 0.355));
    vec3 sky = mix(keyCol.rgb, fillCol.rgb, smoothstep(0.05, 0.72, x));
    vec3 c = sky * music() * (0.04 * bell(r - radius, 0.23) + 0.032 * bell(p.y, 0.23));
    // Both sides are a mirror pair. Each group swings as a unit for four
    // bars, folds in on a build, then splays out from the downbeat.
    for (int j = 0; j < 8; ++j) {
        float i = float(j);
        bool high = j >= 5;
        float lane = high ? (i - 6.0) * 0.5 : (i - 2.0) * 0.25;
        float bank = high ? 0.50 + lane * 0.50 : 0.435 + lane * 0.55;
        bank *= min(1.0, aspect() / 1.72);
        float along = high ? 0.79 - p.y : p.y;
        float reach = high ? 0.37 * cos(phase * 0.5 + 2.2 * lane) - 0.20
                           : -0.07 + 0.35 * swing + lane * fan;
        float pair = (j % 2 == 0) ? 1.0 : -1.0;
        reach += high ? 0.28 * lane * snapLight() : 0.058 * pair * note();
        float target = -bank * (high ? 1.25 : 1.48) + lane * (0.10 + 0.14 * note());
        float slope = mix(reach, target, b);
        float width = 0.0045 + along * (high ? 0.065 + 0.046 * snapLight() : 0.026 + 0.019 * audio.y + 0.018 * thump());
        float d = x - bank - slope * along;
        float beam = bell(d, width) + 0.19 * bell(d, width * 2.5);
        // Stripes from a gobo in the shaft. Only the bright slits open on accents.
        beam *= 0.87 + 0.13 * cos(d / width * 8.0 + phase * 0.5);
        float sourceX = 0.5 + side * bank / aspect();
        vec3 ledC = high ? ledTop(sourceX) : led(sourceX);
        vec3 tint = high ? fillCol.rgb : mix(keyCol.rgb, accCol.rgb, 0.5 + lane);
        float chase = 0.5 + 0.5 * cos(phase * 2.0 - lane * 4.0);
        float open = high ? (0.13 + 0.61 * rig + 1.12 * snapLight()) : (0.35 + 1.42 * thump() + downEnv() * 0.40);
        if (j % 2 == 1) open *= 0.09 + rig + b * 0.55;
        open += (0.70 + 0.43 * pair * call) * flare;
        open *= 0.46 + 0.54 * chase + 0.32 * cue.x;
        c += lamp(ledC, tint) * beam * open * exp(-along * 1.8);
    }
    // A laser scanner at each wing. A narrow, travelling line fans into a
    // sheet on the snare. Its sweep has the same period at every frame rate.
    float sourceX = min(0.78, aspect() * 0.47);
    float blades = 0.023 + 0.048 * rig + 0.078 * snapLight();
    float laser = 0.0;
    for (int k = 0; k < 2; k++) {
        vec2 ray = vec2(sourceX + (k == 1 ? x : -x), p.y - 0.08);
        float beamAngle = atan(ray.y, ray.x) - (0.37 + 0.24 * sin(phase * 0.5) + 0.35 * b);
        float lines = bell(fract(beamAngle / blades + 0.5) - 0.5, 0.052);
        float gate = 1.0 - smoothstep(2.1, 2.6, abs(beamAngle) / blades);
        laser += (0.06 + lines) * gate * exp(-1.35 * length(ray));
    }
    c += accCol.rgb * music() * laser * (rig * 0.32 + b * 0.7 + 0.86 * snapLight() + 0.44 * note()) * (0.55 + 0.45 * cue.w);
    c *= haze;
    // The light leaking from behind the halo catches drifting smoke.
    float rim = bell(r - radius, 0.044) + 0.42 * bell(r - radius, 0.118);
    c += sky * music() * rim * (0.065 + 0.29 * audio.x + 0.42 * cue.x + 0.38 * thump() + 0.16 * flare) * haze;
    c *= mix(0.09, 1.0, smoothstep(radius - 0.045, radius + 0.015, r));
    c += ledSoft(uv.x, 0.03) * bell(p.y, 0.10) * haze * 0.38;
    return c * reflection(uv);
}

vec3 arenaSharp(vec2 uv) {
    vec2 p = stagePoint(uv);
    float x = abs(p.x);
    float aa = max(0.001, 1.0 / res.y);
    vec2 q = p - vec2(0.0, 0.355);
    float r = length(q);
    float a = atan(q.x, q.y) / (2.0 * PI) + 0.5;
    float angle = a * 2.0 * PI;
    float phase = barPhase();
    float radius = haloRadius();
    float d = r - radius;
    float power = 0.42 + 0.54 * level() + 0.45 * cue.x;
    // A ring of 96 short LED battens. Low frequencies sit at 6 o'clock,
    // hats at the crown. The rotating gaps follow the bar, not wall time.
    float f = abs(fract(a + 0.5) - 0.5) * 2.0;
    float band = bandAt(f);
    float sweep = 0.5 + 0.5 * cos(angle * 2.0 + phase);
    vec3 core = mix(keyCol.rgb, fillCol.rgb, 0.5 + 0.5 * sin(angle + phase * 0.25));
    vec3 accent = mix(accCol.rgb, vec3(1.0), 0.18 + 0.26 * cue.x);
    vec3 ring = lamp(led(a), core) * 1.9 + core * music() * 0.45;
    float ticks = smoothstep(0.08, 0.24 + 24.0 * aa, abs(fract(a * 96.0) - 0.5));
    float response = mix(thump(), snapLight(), f) + 0.48 * note();
    float end = 0.011 + band * (0.074 + 0.064 * song.z + 0.044 * cue.x) + 0.025 * response;
    float bars = smoothstep(0.009, 0.009 + aa, d) * (1.0 - smoothstep(end, end + aa, d));
    vec3 c = ring * (bell(d, 0.0035 + aa) * (1.3 + kickEnv()) + ticks * bars * (0.16 + sweep + 0.64 * response));
    c += accent * music() * (bell(d, 0.0016 + aa) * 0.66 + ticks * bell(d - end, aa + 0.001) * 0.44);
    float arcs = smoothstep(0.24, 0.35, cos(angle * 4.0 - phase));
    c += ring * arcs * bell(d + 0.019, 0.0016 + aa) * (0.55 + snareEnv());
    // Two filaments pick up the actual waveform inside the halo. Read
    // forwards and backwards around the circle so the seam stays closed.
    if (r < radius && music() > 0.001) {
        float u = abs(fract(a + rhythm.x / 16.0) * 2.0 - 1.0);
        vec2 signal = traces(u);
        float z = 0.49 + 0.18 * signal.y + 0.088 * sin(angle * 3.0 - phase * 0.5) + 0.082 * note();
        float braid = 0.10 * cos(angle * 5.0 + phase * 0.5) + (0.11 + 0.11 * snapLight()) * (signal.x - signal.y);
        float filament = abs(r - z * radius) - abs(braid) * radius;
        float density = 0.19 + audio.y * 0.54 + 0.54 * note() + 0.32 * strike();
        vec3 inner = mix(core, accent, 0.35 + 0.35 * cos(2.0 * angle - phase));
        c += inner * density * music() * (1.0 - 0.34 * kickEnv())
           * (0.64 * bell(filament, aa + 0.0011) + 0.12 * bell(filament, 0.016));
    }
    // A kick ripples out through the dark centre, like a speaker cone.
    float echo = ages.x * 2.0 / tscale();
    float cone = radius * (1.0 - exp(-echo * 2.4));
    float rim = bell(r - cone, aa + 0.002 + 0.007 * echo);
    c += ring * rim * rhythm.y * exp(-echo * 2.8) * (0.25 + level());
    // On the one, light races down the long wings of the stage in perspective.
    float wing = x - 0.285;
    float lane = log(1.0 + 1.7 * max(0.0, wing)) * 25.0;
    float idx = floor(lane);
    float face = abs(fract(lane) - 0.5);
    float base = 0.044 - 0.019 * wing;
    float h = (p.y - base) / (0.32 + wing * 0.6);
    float meter = bandAt(fract(idx / 16.0));
    float front = bell(wing - ages2.z * 0.85 / tscale(), 0.065);
    float height = 0.15 + 0.34 * meter + 0.18 * level() + 0.11 * sin(idx * 0.82 - phase) + 0.12 * front;
    height += 0.16 * thump() + (0.08 + 0.06 * cos(idx * PI)) * snapLight();
    float grid = smoothstep(0.09, 0.20, abs(fract(h * 26.0) - 0.5));
    float slat = 1.0 - smoothstep(0.25, 0.32, face);
    vec3 side = lamp(led(uv.x), mix(fillCol.rgb, keyCol.rgb, meter));
    if (wing > 0.0 && h > 0.0 && h < height) {
        c += side * slat * grid * (0.19 + 0.75 * front + 0.51 * thump() + 0.29 * strike());
        c += accent * music() * slat * bell(h - height, 0.018) * (0.28 + 0.55 * hatEnv());
    }
    // Footlights and a runway reflected in the floor.
    vec3 foot = lamp(led(uv.x), keyCol.rgb);
    c += foot * bell(p.y - 0.012, 0.002 + aa) * (0.9 + 1.3 * kickEnv());
    float bulb = abs(fract(uv.x * min(96.0, nLeds())) - 0.5);
    c += foot * bell(p.y - 0.018, 0.005 + aa) * bell(bulb, 0.25) * 2.0;
    c *= power * reflection(uv);
    if (uv.y < DECK) {
        float z = (DECK - uv.y) / DECK;
        float u = abs(uv.x - 0.5) * aspect() / (1.0 + 1.95 * z);
        float tracks = bell(u - 0.14, 0.002 + aa) + 0.3 * bell(u - 0.155, 0.002 + aa);
        float pass = bell(z - ages.x * 2.3 / tscale(), 0.22) * rhythm.y;
        c += foot * tracks * (0.18 + 0.65 * pass) * (1.0 - z * 0.55);
    }
    return c;
}
