// Mirage. Successive sinusoidal shears fold a thin veil back through
// itself. The creases are stationary in the flow, so even a quiet chord
// can slowly tease whole new filaments out of the same sheet.
// Each veil has a fixed position and tilt along the flight path. A
// second sheet resolves behind the first as its folds pass the eye.
// Weight depends only on distance, so reversing reveals the same folds.
vec4 mirageField(vec2 p, float sheet) {
    float camera = 0.83 * backingTravel().x + 0.12 * travel.w;
    float id = floor(camera) + sheet;
    float z = sheet - fract(camera);
    float theta = 2.4 * id + fx.z * 6.28;
    vec2 side = vec2(sin(theta), cos(theta));
    vec2 path = vec2(0.19 * sin(camera), 0.11 * cos(1.37 * camera));
    vec2 centre = vec2(0.19 * sin(id), 0.11 * cos(1.37 * id));
    float distance = z / max(0.56, 1.0 + 0.25 * dot(p, side));
    p = spin2(0.57 * side.x + 0.23 * motif.z) * (p * distance + path - centre) + side * 0.13;
    float opacity = smoothstep(0.11, 0.75, z) * (1.0 - smoothstep(1.11, 1.89, z));
    vec4 flow = backingDrift();
    float t = flow.w * 0.39 + 6.28 * fx.z;
    vec2 phase = vec2(0.34 * flow.x, -0.32 * flow.y) + vec2(t, 3.8 * score.w);
    float wind = .16 + .84 * backingMotion();
    vec2 q = spin2(0.38 * sin(t) + 0.56 * (score.w - 0.5)) * p;
    q *= 2.24 + 0.77 * flex.w - 0.31 * flex.x * wind - 0.17 * cue.x;
    q.y += (0.42 + 0.17 * timbre.x) * sin(1.81 * q.x + phase.y + 0.95 * motif.x);
    q.x += 0.62 * cos(1.45 * q.y + phase.x);
    float warp = 0.18 + 0.16 * motif.w + 0.12 * flex.y * wind;
    vec2 layer = q;
    float scale = 1.0;
    for (int j = 0; j < 4; ++j) {
        vec2 push = sin(layer.yx + phase + 0.55 * sin(layer + t));
        q += scale * warp * push;
        layer = 1.85 * mat2(0.80, -0.60, 0.60, 0.80) * (layer + 0.48 * push);
        scale *= 0.43;
        phase = phase.yx * vec2(-1.0, 1.0) + vec2(1.6, 2.2);
    }
    float d = q.y + 0.29 * cos(3.0 * q.x + t);
    float veil = 0.68 * q.y - 0.69 * cos(1.4 * q.x - flow.z * 0.34) + 0.17 * sin(3.5 * q.y);
    return vec4(d, veil, q.x + 0.87 * side.y, opacity);
}

// Two fans rake through the vapour at different depths.
// Invert the angular fan to find just the beam passing through p.
// This keeps the shafts anchored as they widen and cross one another.
vec3 mirageShaft(vec2 p, float side, float t, bool fine) {
    // Let the viewer pass each fan in turn. Stagger the two sides by
    // half a span so one lights the folds while the other recedes.
    float position = backingTravel().x;
    float bend = 0.78 * position + 0.66 * side;
    float phase = fract(0.51 * position + 0.25 * side + 0.13);
    float reach = 1.49 - 1.12 * phase;
    float weight = smoothstep(0.0, 0.23, phase) * (1.0 - smoothstep(0.70, 1.0, phase));
    p = spin2(0.14 * sin(bend)) * p * reach;
    p += vec2(0.067 * sin(bend), 0.11 * cos(bend));
    float ph = barPhase() * 0.25 + 6.28 * fx.z;
    float lock = cue.z * backingMotion();
    float spread = 0.098 + 0.058 * level() + 0.038 * flex.x * backingMotion() - 0.066 * flex.w + 0.052 * motif.w;
    float head = side > 0.0 ? 0.31 * sin(t) + 0.21 * sin(ph) * lock
                             : 0.28 * cos(0.69 * t) + 0.17 * cos(2.0 * ph) * lock;
    vec2 ray = vec2(p.x * side + 0.59 * aspect(), p.y - side * 0.37);
    float range = max(0.001, length(ray));
    float pan = -side * 0.41 + head * (1.0 - 0.68 * song.z);
    float fan = (atan(ray.y, ray.x) - pan) / spread;
    float i = round(fan);
    float u = clamp(0.5 + 0.119 * i, 0.0, 1.0);
    // Let bass and treble move independently, with the two sets of
    // voices meeting in the mids where a held chord colours both.
    float bin = side > 0.0 ? 0.58 * u : 1.0 - 0.64 * u;
    vec3 v = voice(bin);
    float chord = pitchAt((int(11.9 * bin) * 7) % 12);
    float chase = 0.5 + 0.5 * lock * cos(i * 1.66 - side * (ph * 4.0 + 0.41 * t));
    float width = 0.19 + 0.084 * v.y + 0.13 * chase + 0.11 * v.z;
    float d = (fan - i) / width;
    float gate = (1.0 - smoothstep(3.2, 4.4, abs(fan))) * exp(-range * 0.86);
    gate *= weight * smoothstep(0.04, 0.32, range) * (0.018 + 0.27 * motif.w + 0.18 * v.z);
    float power = (0.13 + 0.49 * v.x + 0.76 * v.z + 0.31 * chord) * (0.44 + 0.83 * chase);
    vec3 light = dye(motif.x + 0.17 * bin + 0.12 * side);
    if (fine) {
        // The soft pass keeps a long trail. Lay the newest narrow strand
        // over it in focus, integrating across the pixel near the source.
        float px = (0.64 * reach / (res.y * range) + 0.0014) / (spread * width);
        float core = bell(d, 0.28 + px) * (0.28 / (0.28 + px));
        float sideband = bell(abs(d) - 1.4, 0.18 + px) * (0.18 / (0.18 + px));
        vec3 ice = glintColour(light);
        return ice * gate * (power + 0.17 * v.y) * (0.69 * core + 0.21 * sideband);
    }
    float slit = bell(d, 1.0) + 0.23 * bell(d, 2.45) + 0.14 * bell(abs(d) - 1.8, 0.33);
    return light * slit * gate * power;
}

vec3 mirageDistance(vec2 p, float t, float opaque, float rim) {
    // A distant veil drifts against the foreground. Spectrum changes
    // arrive late here, as if carried away on the wake of a nearby fold.
    vec2 q = spin2(-0.49 + 0.23 * cos(t * 0.53)) * p * (1.0 - 0.09 * travel.w);
    q += vec2(0.063 * sin(0.62 * backingTravel().x), 0.045 * cos(0.47 * backingTravel().x));
    float x = 0.5 + 0.46 * sin(2.8 * q.x + 0.31 * t);
    float past = spectrumAt(x, 0.40 + 0.75 * x);
    float ridges = 0.19 * sin(3.8 * q.x + 0.63 * t) + 0.064 * sin(8.7 * q.x - 0.84 * t);
    float d = q.y - ridges + 0.13 * cos(0.59 * t) - 0.041 * past;
    float mist = fbm(q * vec2(3.5, 6.4) + vec2(-0.26, 0.16) * t);
    float shafts = 0.14 + 1.85 * mist * mist;
    float strand = bell(d, 0.204) * (0.18 + 0.36 * mist);
    vec3 rear = dye(motif.x + 0.18 * x + 0.21) * strand * (0.096 + 0.25 * past);
    rear += mirageShaft(p, -1.0, t, false) * shafts;
    // The distant beams disappear behind the coloured veil. The nearer
    // fan catches its leading edge, picking out the folds from the front.
    vec3 nearFan = mirageShaft(p, 1.0, t, false) * shafts;
    return rear * (1.0 - 0.89 * opaque) + nearFan * (0.52 + 0.52 * opaque + 0.73 * rim);
}

float mirageOpacity(vec4 f) {
    return max(bell(f.x, 0.31), 0.74 * bell(f.y, 0.16)) * f.w;
}

// An aurora between the two passing veils. A new note lifts the middle,
// then flows down both wings. Shearing the hanging fibres before bending
// the hem lets it curl back over itself as the camera crosses a pleat.
vec4 mirageCurtain(vec2 p, float t, bool fine) {
    float wind = backingMotion();
    float position = backingTravel().x;
    vec4 flow = backingDrift();
    float turn = 6.28 * motif.x;
    vec2 q = spin2(0.14 * motif.z + 0.068 * sin(0.44 * position)) * p;
    q *= 1.0 - 0.15 * travel.w * wind + 0.13 * arrange.w;
    float x = q.x + 0.11 * sin(3.9 * q.y + 0.71 * position + turn);
    float pleat = (3.8 + 1.8 * motif.x) * x + 0.56 * sin(8.7 * x - t) + turn;
    // Guitar ripples the hem. Keys put fine pleats in the curtain,
    // while sustained parts raise the canopy around the soloist.
    vec4 part = playing();
    pleat += .52 * rootTurn() + .36 * part.w * sin(7. * x + t);
    float pitch = leadAt(abs(x) * 1.69);
    pitch += .26 * part.x * sin(19. * x - flow.y) + .71 * soloLift() * bell(x, .32);
    float surge = bell(abs(x) - 1.15 * (1.0 - arrange.y), 0.16) * smoothstep(0.0, 0.23, arrange.y);
    // The hem rises in the middle on the beat. Its crest runs out
    // along both wings, lifting the fibres and catching the light.
    // Keep the pitch contour visible when the curtain draws in.
    float swing = cos(2.0 * PI * (tm.z - 0.88 * (sqrt(x * x + 0.0016) - 0.04)));
    float lock = cue.z * music() * smoothstep(0.08, 0.52, travel.z) * wind;
    float crest = 0.5 + 0.5 * swing;
    crest *= crest * lock;
    // Let the aurora settle to a line over still water. Snares send
    // a fold inward from each tip, against the outgoing beat crest.
    float tuck = bell(abs(x) - .74 + 2.9 * ages2.x / tscale(), .17) * wind * music() * keyCol.a;
    float spread = (0.14 + 0.86 * wind) * (1.0 - 0.64 * arrange.w);
    float lift = (0.076 + 0.062 * motif.w) * spread + 0.051 * surge;
    float d = q.y - 0.063 - (.064 + .075 * wind) * pitch - lift * sin(pleat);
    d += .047 * tuck - .032 * spread * sin(2.4 * pleat + t);
    d += 0.074 * arrange.w - 0.091 * surge - lock * (0.046 + 0.027 * aim.w) * swing;
    vec3 v = voice(0.51 + 0.51 * x);
    float height = 0.058 + spread * (0.062 + 0.14 * v.y + 0.13 * timbre.y);
    height += .083 * (part.z + backingParts.x) + .027 * part.y * (1. + cos(36. * x + pleat))
            + .043 * (backingParts.y + voicing.w) + .074 * spot.x;
    height += 0.15 * surge + 0.14 * crest + 0.077 * aim.w * wind + .068 * tuck;
    float shine = 0.5 + 0.5 * cos(pleat - 0.87 * flow.y);
    float light = 0.46 + 0.45 * melody.y + 0.26 * shine + 0.65 * surge + 0.51 * crest;
    light += .23 * drumPart() * shine + .21 * lowPart() * bell(x, .41);
    light += 0.84 * melody.w * bell(x, 0.27) + 0.29 * v.z;
    vec3 silk = dye(motif.x + 0.18 * x + 0.13 * pitch + 0.08 * shine + 0.44 * d);
    float opacity = bell(d - 0.11 * height, 0.054 + 0.52 * height) * (0.32 + 0.23 * melody.y + 0.16 * arrange.x);
    if (!fine) {
        float rays = 0.21 + 0.93 * vnoise(vec2(32.0 * x + 1.6 * pleat, 0.61 * flow.z));
        float wash = bell(d - 0.31 * height, height) * smoothstep(-0.048, 0.007, d);
        return vec4(silk * light * (0.47 * bell(d, 0.025) + 0.57 * wash * rays), opacity);
    }
    float px = max(0.0005, 0.54 * fwidth(d));
    float hem = fineLine(d, 0.002, px) * 0.004 / (0.004 + px);
    float fibre = 71.0 * x + 2.1 * sin(3.1 * pleat + 0.41 * flow.z) + 0.32 * d;
    float rib = bell(fract(fibre) - 0.5, 0.13) * (1.0 - smoothstep(0.19, 0.54, fwidth(fibre)));
    rib *= 0.21 + 1.13 * vnoise(vec2(0.72 * fibre, 0.64 * t));
    rib *= bell(d, height) * smoothstep(-0.003, 0.018, d);
    // The lower edge catches a second colour when the harmony turns.
    float lower = d + height * (0.17 + 0.16 * sin(1.7 * pleat + turn));
    float lipPx = 0.52 * fwidth(lower);
    float lip = fineLine(lower, 0.0016, lipPx) * 0.004 / (0.004 + lipPx);
    vec3 pearl = glintColour(silk);
    vec3 c = pearl * ((0.75 + 0.75 * melody.w + 0.32 * v.z) * hem + rib * (0.23 + 0.55 * timbre.z));
    c += dye(motif.x + 0.43 + x) * lip * (0.22 + 0.68 * motif.y + 0.61 * arrange.z);
    return vec4(c * light, opacity);
}

vec3 mirageGlow(vec4 f) {
    float sweep = 0.5 + 0.5 * sin(2.6 * f.z + 1.14 * backingDrift().y);
    float u = motif.x + 0.079 * f.z + 0.07 * f.y;
    vec3 silk = dye(u);
    vec3 smoke = dye(u + 0.38 + 0.13 * sin(f.x * 2.2));
    float pool = bell(f.x, 0.44 + 0.11 * thump());
    float fold = bell(f.y, 0.25 + 0.10 * snapLight());
    float ink = (0.32 + 0.42 * sweep + 0.30 * level()) * (1.0 + 0.71 * note());
    vec3 c = silk * ink * (0.33 * pool + 0.38 * bell(f.x, 0.071));
    c += smoke * (0.22 * fold + 0.37 * bell(f.y, 0.041)) * (1.13 - 0.59 * sweep + 0.69 * snapLight());
    c += silk * smoke * 0.073 * bell(f.y + f.x, 0.77);
    return c * f.w;
}

vec3 mirageLight(vec2 uv) {
    vec2 p = plane(uv);
    float t = backingDrift().w * 0.39 + fx.z * 6.28;
    vec4 front = mirageField(p, 1.0);
    vec4 rear = mirageField(p, 2.0);
    float opaque = mirageOpacity(front);
    float rim = max(front.w * bell(abs(front.x) - 0.16, 0.084), rear.w * bell(abs(rear.x) - 0.16, 0.084));
    vec4 aurora = mirageCurtain(p, t, false);
    vec3 c = mirageGlow(front) + mirageGlow(rear) * (1.0 - 0.84 * opaque) * (1.0 - aurora.a);
    c *= 0.11 + 0.24 * arrange.x + 0.16 * timbre.w;
    c += aurora.rgb * (1.0 - 0.58 * opaque * arrange.x);
    c += mirageDistance(p, t, max(opaque, mirageOpacity(rear)), rim)
       * (0.27 + 0.19 * arrange.x + 0.36 * level() + 0.26 * note() + 0.19 * cue.x) * (1.0 - 0.71 * aurora.a);
    // Fold older colour into two eddies. A chase on a physical strip
    // displaces the smoke on that half without bending the live creases.
    float chase = mix(fx2.x, fx2.y, smoothstep(-0.2, 0.2, p.x));
    vec2 v = vec2(cos(4.8 * p.y - t), sin(3.1 * p.x + 0.26 * backingDrift().y)) * 0.14;
    v += vec2(0.28 * chase, 0.08) + p * (0.38 * thump() - 0.16 * song.z);
    v *= mix(1., bedPath.w, rhythm.w);
    vec2 camera = backingTravel().xy;
    vec2 tangent = vec2(0.19 * cos(0.83 * camera.x), -0.15 * sin(1.14 * camera.x));
    v += (p - tangent) * camera.y * (0.83 + 0.46 * opaque);
    vec2 back = uv - min(tm.y, 0.06) * v / vec2(aspect(), 1.0);
    return max(c, echoAt(back, 4.65 + 2.1 * travel.z));
}

vec3 mirageLace(vec4 f, float kick, out float gleam) {
    float u = motif.x + 0.079 * f.z + 0.07 * f.y;
    float aa = max(0.001, 0.54 * fwidth(f.x));
    // The thin film catches light at an oblique angle. Anti-alias the
    // close threads to a wash while the stretched ones stay separate.
    vec4 flow = backingDrift();
    float thread = 9.0 * f.x + 0.42 * sin(9.4 * f.z + 0.48 * flow.z) + 0.13 * f.y;
    float px = fwidth(thread);
    float filament = bell(fract(thread) - 0.5, 0.077 + 0.43 * px) * (0.077 / (0.077 + 0.43 * px));
    filament = mix(filament, 0.10, smoothstep(0.26, 0.69, px));
    float lace = filament * bell(f.x, 0.34) * (0.62 + 0.45 * cos(4.8 * f.y + flow.z));
    float edge = fineLine(f.x, 0.009, aa) * (0.013 / (0.013 + aa));
    float reverse = bell(f.y, 0.009 + 0.59 * fwidth(f.y));
    gleam = 0.5 + 0.5 * sin(10.0 * f.x + 3.8 * f.z - flow.w);
    float tone = pitchAt(int(clamp(6.0 + 2.7 * f.z, 0.0, 11.0)));
    vec3 glass = dye(u + 0.18 * gleam + 0.16 * f.x);
    vec3 lip = dye(u + 0.42 - 0.12 * gleam);
    vec3 c = glass * (lace * (0.88 + score.x + tone) + edge * (0.76 + 0.91 * gleam + kick));
    c += lip * reverse * (0.24 + 0.61 * (1.0 - gleam) + 0.68 * snapLight());
    c += vec3(music()) * edge * gleam * (0.13 + 0.52 * strike());
    return c * f.w;
}

// Grazing incidence gives a dark foreground and long reflected streaks.
// Each kick starts a separate swell at the far shore. Keep the gaps
// between hits as they cross the lake and let the highs ruffle the crests.
vec3 mirageWater(vec2 p, vec3 sky) {
    float position = backingTravel().x;
    float horizon = -0.216 + 0.023 * motif.w + 0.018 * sin(0.34 * position);
    float h = p.y - horizon;
    vec3 mist = dye(motif.x + 0.19) * (0.054 + 0.056 * timbre.y);
    sky += mist * bell(h, 0.14);
    if (h > 0.155) return sky;
    float x = p.x + 0.081 * sin(0.69 * position);
    float shore = fbm(vec2(3.6 * x, fx.z * 26.0)) * (0.031 + 0.093 * smoothstep(0.16, 0.86, abs(x)));
    float ridge = vnoise(vec2(x * 13.0 + 0.12 * position, fx.z * 9.0)) * 0.51 * shore;
    float aa = max(0.0007, 0.82 / res.y);
    sky = mix(mist * 0.47, sky, smoothstep(shore - 0.003, shore + 0.003, h));
    sky = mix(mist * 0.079, sky, smoothstep(ridge - aa, ridge + aa, h));
    if (h > aa) return sky;
    float depth = max(0.0, -h);
    vec2 sea = vec2(5.8 * x, 11.0 * log(0.068 + depth) - 2.7 * position);
    float chop = vnoise(sea) - 0.5;
    float crossWind = vnoise(sea * vec2(2.9, 2.3) + vec2(0.0, backingDrift().z)) - 0.5;
    float wind = .12 + .88 * backingMotion();
    float slope = (chop + (0.45 + 0.31 * timbre.z) * crossWind) * wind;
    float rate = mix(2.0, clamp(tm.w / 60.0, 0.8, 3.6), cue.z);
    vec4 age = min(kicks * rate, vec4(3.0));
    float path = depth + 0.018 * chop + 0.022 * x * x;
    vec4 delta = (path - age * (0.073 + 0.024 * age)) / (0.007 + 0.043 * depth);
    float swell = min(1.0, dot(exp(-delta * delta), 1.0 - smoothstep(2.1, 2.8, age))) * music() * keyCol.a * wind;
    float y = depth * 1.33 + slope * (0.044 + 0.49 * depth + 0.14 * swell);
    float reflectedX = p.x + 0.051 * depth * crossWind * wind;
    vec2 uv = vec2(0.5 + reflectedX / aspect(), 0.5 + horizon + max(0.0, y));
    vec3 reflection = textureLod(prevTex, fbUV(uv), 0.0).rgb;
    float shimmer = bell(slope + 0.17, 0.063) * (0.16 + 0.65 * swell + 0.36 * hatEnv());
    vec3 water = mist * 0.13 + reflection * (0.37 - 0.71 * depth + shimmer + 0.26 * crossWind);
    water += mist * swell * (0.54 + 2.1 * shimmer + 0.68 * crossWind);
    return mix(water, sky, smoothstep(-aa, aa, h));
}

vec3 mirageSharp(vec2 uv, vec3 base) {
    vec2 p = plane(uv);
    vec4 front = mirageField(p, 1.0);
    vec4 rear = mirageField(p, 2.0);
    float kick = 0.42 * thump() + 0.35 * cue.x;
    float t = backingDrift().w * 0.39 + 6.28 * fx.z;
    float opaque = mirageOpacity(front);
    vec4 aurora = mirageCurtain(p, t, true);
    float a, b;
    vec3 c = mirageLace(front, kick, a);
    c += mirageLace(rear, kick, b) * (1.0 - 0.84 * opaque) * (1.0 - aurora.a);
    float gleam = mix(b, a, front.w);
    float screen = max(aurora.a, max(opaque, mirageOpacity(rear)));
    c *= 0.087 + 0.19 * arrange.x + 0.22 * timbre.z;
    c += aurora.rgb * (1.0 - 0.58 * opaque * arrange.x);
    c += mirageShaft(p, -1.0, t, true) * (1.0 - screen) * (0.54 + 0.39 * gleam);
    c += mirageShaft(p, 1.0, t, true) * (0.46 + 0.62 * screen + 0.43 * gleam);
    // Pinpoints of suspended matter only catch light inside the shafts.
    float suspension = 1.0 - smoothstep(0.075, 0.76, screen);
    c += dust(uv, base) * suspension * (0.23 + 0.47 * snapLight());
    return mirageWater(p, base * (0.64 + 0.23 * level() + 0.73 * kick) + c);
}

// Scatter. Each beat breaks a folded plane into a new set of bright
// faults. A learned hit strains the same fracture before it separates.
// The old image refracts through the moving cells of the next one.
vec2 scatterFocus(float seed) {
    return vec2((hash12(vec2(seed, 17.3)) - 0.5) * 0.88 * aspect(),
                (hash12(vec2(seed, 4.1)) - 0.5) * 0.65);
}

vec2 scatterPath(float z) {
    return vec2(0.15 * sin(0.88 * z), 0.13 * cos(0.93 * z + 6.28 * fx.z));
}

// A continuous cut runs through the folded glass. The two sides slip
// past one another while the bass opens a dark cavity between them.
// The same section always breaks along the same sequence of facets.
vec3 scatterSplit(inout vec2 p, out vec2 slope) {
    float position = backingTravel().x;
    float support = backingMotion();
    float turn = 0.94 + 0.73 * motif.z + 0.21 * sin(0.65 * position) + 0.56 * (motif.x - 0.5);
    // Recut the two scales of teeth and open the glass along the lead.
    vec4 part = playing();
    turn += .21 * rootTurn() + .14 * (part.z - part.w);
    vec2 q = spin2(turn) * (p - 0.45 * scatterPath(position));
    float stretch = 1.0 - 0.19 * travel.w;
    float x = q.x * stretch;
    float lag = abs(x) * 1.94;
    vec2 freq = vec2(2.1, 5.7) + vec2(.37 * part.y, 1.3 * part.x);
    vec2 tilt = vec2(0.43, 0.098);
    vec2 tooth = fract(x * freq + vec2(motif.x, 0.082 * backingDrift().y)) - 0.5;
    vec2 saw = abs(tooth) - 0.25;
    float contour = .103 + .107 * support;
    contour += .11 * (spot.x + backingParts.x);
    float d = q.y - .097 * soloLift() - contour * leadAt(lag) + dot(saw, tilt);
    float split = bell(abs(x) - 0.96 * (1.0 - arrange.y), 0.17) * smoothstep(0.0, 0.2, arrange.y);
    // Let the plates heel apart and meet again just before the beat.
    // Without a hit they barely part. Gather the glass in a build and
    // let the two banks slip past each other on the return.
    float pry = smoothstep(0.0, 0.22, tm.z) * (1.0 - smoothstep(0.26, 0.88, tm.z));
    float recent = exp(-2.6 * min(ages.x, ages2.x) / tscale());
    pry *= cue.z * music() * support * (0.44 + 0.56 * recent);
    float gap = 0.008 + (.11 + .89 * support) * (0.035 * timbre.x + 0.063 * timbre.w) + 0.092 * split;
    gap += (0.081 + 0.071 * aim.w) * max(pry, cue.x);
    gap += .036 * spot.x + .02 * (lowPart() + drumPart());
    gap *= 1.0 - 0.84 * arrange.w;
    float spread = 0.47 + 0.39 * motif.w;
    gap *= bell(x, spread) * (1.0 + 1.76 * saw.x);
    float side = d / max(abs(d), 0.003);
    // Keep a crisp outline, but round the normal over a small distance
    // either side of a corner. A screen-space derivative at the tip
    // made a glint abruptly flip direction in two-pixel blocks.
    float reach = max(0.008, 2.4 / res.y);
    vec2 facet = sign(tooth) * min(freq, (0.25 - abs(saw)) / reach);
    float rise = (leadAt(lag + 1.94 * reach) - leadAt(lag - 1.94 * reach)) / (2.0 * reach);
    float bend = dot(facet, tilt) - contour * rise * clamp(x / reach, -1.0, 1.0);
    float openSlope = gap * (1.76 * facet.x / (1.0 + 1.76 * saw.x) - 2.0 * x / (spread * spread));
    slope = spin2(-turn) * vec2(stretch * (side * bend - openSlope), side);
    // Alternate the shear along the break. Each plate returns to rest
    // before the direction changes. A solo leaves just the pitched seam.
    float slip = (2. * mod(beat.x, 2.) - 1.) * pry * (1. - arrange.w);
    p += spin2(-turn) * vec2(.75 * gap + .051 * melody.z + .097 * slip, -gap) * side * bell(d, .36);
    return vec3(d, x, gap);
}

vec3 scatterFold(vec2 p, out vec3 seam, out vec2 slope) {
    seam = scatterSplit(p, slope);
    float strain = .13 + .87 * backingMotion();
    vec4 flow = backingDrift();
    float t = 0.37 * flow.w + 6.28 * fx.z;
    vec2 impact = p - scatterFocus(sseed.x);
    vec2 bass = p - scatterFocus(kseed.x);
    vec2 pull = p - scatterFocus(aim.x);
    vec2 squeeze = p - scatterFocus(aim.y);
    float snare = exp(-ages2.x * 5.3 / tscale());
    float wind = max(0.0, score.y);
    float load = max(0.0, score.z);
    p += pull * wind * wind * bell(length(pull), 0.35) * 0.77 * strain;
    p += squeeze * load * load * bell(length(squeeze), 0.49) * 0.62 * strain;
    p -= bass * bell(length(bass), 0.64) * (0.56 * kickEnv() + 0.16 * thump()) * strain;
    p += vec2(-impact.y, impact.x) * bell(length(impact), 0.47) * snare * (0.42 + 0.44 * cue.w) * strain;
    // See the distant faults through the closer, freely moving glass.
    // Turning around the same bend shifts the deep field much less.
    p = p * (1.0 - 0.24 * travel.w) + scatterPath(backingTravel().x) * 0.57;
    p += p * ((0.016 + 0.066 * timbre.w * strain) * sin(6.7 * length(p) - 2.34 * backingTravel().x));
    p = spin2(t * 0.31 + 1.21 * score.w) * p;
    p *= 1.33 - 0.12 * cue.x + 0.28 * flex.w;
    p += (0.006 + 0.018 * flex.y * strain) * sin(8.7 * p.yx + vec2(t, -0.27 * flow.y));
    // Load each length of the fault with a different note. As the note
    // decays the two sides spring back at different speeds, including
    // during melodic passages with no percussion to launch fragments.
    float u = .5 + .43 * p.x + .14 * sin(4. * p.y + t);
    vec3 stress = voice(u) * strain;
    float recoil = stress.y - stress.x;
    p.y += (.046 * stress.x - .027 * recoil) * sin(9. * p.x + t);
    p.x += (.022 * stress.z + .015 * recoil) * sin(7. * p.y - t);
    mat2 turn = spin2(0.64 + 0.29 * sin(t) + 0.16 * flex.z * strain + 0.21 * (motif.x - 0.5));
    vec2 cut = vec2(0.46 + 0.12 * sin(0.61 * flow.x), 0.28 + 0.085 * cos(0.66 * flow.y));
    vec2 nearest = vec2(1.0);
    float branch = 0.0;
    for (int j = 0; j < 4; ++j) {
        p = turn * abs(p) * 1.48 - cut;
        float line = abs(p.x + p.y * 0.43);
        branch = line < nearest.x ? float(j) : branch;
        nearest = min(nearest, vec2(line, abs(p.y - 0.18 * p.x)));
    }
    return vec3(nearest, branch + 0.21 * p.y);
}

// Break the predicted crease into two strips of tumbling fragments.
// Inverse-project a point onto the travelling sheet to find its shard.
// A kick peels off broad flakes. Snare slivers travel faster and roll,
// alternately showing a bright face and a very thin edge.
void scatterFlight(inout vec3 c, vec2 p, float seed, float age, bool snare) {
    // A hit launches its own pieces even off the grid. At a known tempo
    // they fly out in a third of a beat and return to the same crease.
    float rate = clamp(tm.w / 60.0, 0.8, 3.6);
    float time = age * mix(snare ? 0.855 : 0.62, rate * (snare ? 1.17 : 1.0), cue.z);
    if (time >= 1.0 || time <= 0.0) return;
    float arc = smoothstep(0.0, 0.36, time) * (1.0 - smoothstep(0.38, 1.0, time));
    float flight = mix(time, arc * (0.48 + 0.19 * aim.w), cue.z) * (1.0 - 0.76 * arrange.w);
    flight *= .08 + .92 * backingMotion();
    float depth = 1.0 - flight * ((snare ? 0.61 : 0.48) + 0.18 * travel.w + 0.09 * travel.z);
    vec2 q = spin2(seed) * (p * depth - scatterFocus(seed));
    float spacing = snare ? 0.071 : 0.115;
    float id = round(q.x / spacing);
    float side = sign(q.y);
    float h = hash12(vec2(seed + 11.6 * side, id));
    float phase = fract(h * 19.34);
    float spread = (0.18 + 0.48 * h) * flight;
    vec2 v = vec2(q.x - spacing * id, abs(q.y) - spread);
    if (abs(v.y) > 0.51 * spacing) return;
    // Sample the spectrum and LED colour at the instant of separation
    // so the pieces stay lit by their own hit during the next one.
    float bin = snare ? 0.33 + 0.65 * phase : 0.06 + 0.45 * h;
    float captured = spectrumAt(bin, age);
    float lit = voice(bin).z;
    float roll = sin(6.28 * h + (snare ? 13.0 : 7.0) * flight * (0.68 + phase));
    float extent = spacing * (0.13 + 0.21 * phase + 0.10 * captured);
    float width = extent * (snare ? 0.37 : 0.65) * (0.18 + 0.82 * abs(roll));
    float angle = 4.2 * phase + (h - 0.5) * 11.0 * flight;
    vec2 local = spin2(angle) * v;
    float slope = local.x / extent;
    // Break the sides along two asymmetric facets. The slant and the
    // bevel stay fixed to the fragment while it tumbles towards the eye.
    float skew = slope * (0.37 - 0.59 * h);
    float bevel = abs(local.y + width * skew) - width * (0.64 - (0.12 + 0.47 * phase) * slope);
    float ends = abs(local.x - 0.11 * local.y) - extent * 0.91 + 0.49 * abs(local.y);
    float d = max(ends, bevel);
    float aa = max(0.00042, depth * 0.82 / res.y);
    if (d > 0.003 + aa * 2.0) return;
    float face = 1.0 - smoothstep(-aa, aa, d);
    float lip = bell(d, 0.00059 + aa);
    float glint = bell(roll - 0.45 * side, 0.26);
    float alpha = smoothstep(0.0, 0.079, time) * (1.0 - smoothstep(0.57 + 0.22 * cue.z, 1.0, time));
    alpha *= bell(q.x, 0.54) * smoothstep(0.021, 0.084, spread);
    alpha *= snare ? 0.43 + 0.57 * timbre.z : 0.37 + 0.63 * timbre.x;
    vec3 tint = dye(0.046 * seed + 0.34 * h + 0.12 * roll);
    vec3 memory = histAt(bin, age);
    float fold = local.y + width * (skew + (0.21 + 0.24 * h) * slope);
    float facet = smoothstep(-aa, aa, fold);
    vec2 normal = spin2(-seed - angle) * vec2(0.42 * roll, facet - 0.5);
    vec2 uv = 0.5 + (p + normal * (0.053 + 0.064 * flight)) / vec2(aspect(), 1.0);
    vec3 refracted = textureLod(prevTex, fbUV(uv), 0.0).rgb;
    vec3 glass = mix(tint, memory, 0.36) * (0.056 + 0.28 * captured + glint * (0.31 + 0.96 * facet));
    glass = mix(glass, 1.36 * refracted, 0.21 + 0.45 * facet);
    vec3 silver = glintColour(tint);
    alpha *= music() * (0.41 + 0.51 * level() + 0.07 * cue.x) * (0.60 + 0.4 * cue.w);
    c = mix(c, glass, face * alpha * 0.96);
    float shine = lip * (0.052 + 0.32 * lit + 0.65 * glint) + face * bell(fold, aa + 0.0007) * (0.19 + glint);
    c += alpha * silver * shine;
}

// Behind the tumbling chips lie larger, slowly turning panes. Cast
// the sightline through successive depths, back to front. The moving
// viewpoint determines which part of the fault each facet refracts.
void scatterPane(inout vec3 c, vec2 p, float layer) {
    float camera = 1.15 * backingTravel().x + 0.14 * travel.w;
    float id = floor(camera) + layer;
    float z = 0.79 * (layer - fract(camera));
    float alpha = smoothstep(0.07, 0.45, z) * (1.0 - smoothstep(0.96, 2.37, z));
    alpha *= 0.17 + 0.72 * arrange.x + 0.11 * motif.y;
    if (alpha < 0.001) return;
    float angle = 2.4 * id + 0.22 * backingDrift().w + 0.24 * motif.z;
    float spacing = 0.34;
    vec2 path = scatterPath(backingTravel().x);
    vec2 cell = spin2(angle) * (path + p * z) / spacing;
    float h = hash12(floor(cell) + vec2(id, fx.z * 17.0));
    if (h < 0.39) return;
    vec2 jitter = fract(h * vec2(17.31, 31.7)) - 0.5;
    float spin = h * 6.28 + jitter.x * backingDrift().y;
    vec2 q = spin2(spin) * (fract(cell) - 0.5 - jitter * 0.16);
    float tilt = sin(6.28 * h + 0.83 * backingDrift().x);
    float w = 0.064 + (0.092 + 0.062 * jitter.y) * abs(tilt);
    // Planes are defined in world units. The same geometry comes
    // back into view on a slowdown, with the opposite apparent motion.
    // Let each crack break at different angles on either end. A second
    // cut across the broad face catches light as the pane rolls.
    float cut = q.y + q.x * w * (0.40 + 0.62 * jitter.x);
    float width = w * (0.73 - q.x * (0.96 + 1.27 * jitter.y));
    float extent = 0.28 + 0.094 * jitter.x;
    float ends = abs(q.x + q.y * jitter.y) + abs(q.y) * (0.54 + 0.61 * jitter.x) - extent;
    float edge = max(abs(cut) - width, ends);
    float aa = max(0.0007, z / (res.y * spacing));
    // Close panes cut the light reaching the broken surface behind
    // them. Their penumbra is widest on the side away from the split.
    float penumbra = (0.041 + 0.055 * z) * (0.72 + 0.28 * tilt);
    c *= 1.0 - 0.56 * alpha * (1.0 - smoothstep(-aa, penumbra, edge));
    if (edge > 0.008 + aa * 2.0) return;
    vec3 v = voice(fract(h * 8.19));
    float crease = cut - (0.42 + jitter.x) * q.x * w - 0.56 * w * jitter.y;
    float facet = smoothstep(-aa, aa, crease);
    vec2 normal = spin2(-spin - angle) * vec2(0.32 * tilt, facet - 0.46);
    vec2 offset = normal * (0.13 + 0.085 * v.x) / ((z + 0.32) * vec2(aspect(), 1.0));
    vec2 view = 0.5 + p / vec2(aspect(), 1.0) + offset;
    // Dispersion is strongest on the nearest turning facets. Restrict
    // the extra samples to pixels that actually see a pane.
    vec2 shear = offset * (0.007 + 0.049 * timbre.z + 0.039 * arrange.z);
    vec3 glass = textureLod(prevTex, fbUV(view), 0.0).rgb;
    glass.r = textureLod(prevTex, fbUV(view + shear), 0.0).r;
    glass.b = textureLod(prevTex, fbUV(view - shear), 0.0).b;
    float face = 1.0 - smoothstep(-aa, aa, edge);
    float lip = bell(edge, 0.003 + aa);
    float glint = bell(tilt - 0.52 * facet + 0.71 * q.x, 0.24);
    vec3 tint = dye(h + 0.21 * facet + 0.23 * q.x);
    vec3 light = glintColour(tint);
    float power = alpha * (0.72 + 0.18 * travel.z + 0.10 * v.y);
    glass = glass * (0.26 + 1.14 * facet) + tint * (0.019 + 0.089 * v.x);
    glass += light * glint * (0.096 + 0.52 * facet + 0.32 * v.z);
    c = mix(c, glass, power * face);
    c += light * power * lip * (0.051 + 0.71 * glint + 0.45 * v.z);
    c += light * power * face * bell(crease, 0.003 + aa) * (0.089 + 0.61 * glint);
}

// A slit of light travels under the plates. Its source follows the lead.
// As the plates separate more of it reaches the air and the cut edges.
float scatterSpot(vec3 seam) {
    return bell(seam.y + 0.18 * melody.x * melody.y - 0.14 * sin(0.79 * backingTravel().x),
                0.17 + 0.23 * motif.w + 0.18 * timbre.w);
}

vec3 scatterLight(vec2 uv) {
    vec2 p = plane(uv);
    vec3 seam;
    vec2 slope;
    vec3 f = scatterFold(p, seam, slope);
    float field = motif.x + 0.051 * f.z + 0.091 * p.x;
    float heat = 0.62 + 0.40 * level() + 0.70 * thump() + 0.33 * cue.x;
    vec3 c = dye(field) * (0.36 * bell(f.x, 0.027) + 0.096 * bell(f.x, 0.091)) * heat;
    c += dye(field + 0.44) * bell(f.y, 0.016) * (0.155 + 0.28 * snapLight() + 0.19 * note());
    float edge = abs(seam.x) - seam.z;
    c *= (0.069 + 0.19 * arrange.x) * smoothstep(-0.002, 0.037, edge);
    vec3 light = dye(motif.x + 0.16 * seam.y + 0.32 * smoothstep(-0.007, 0.007, seam.x));
    float spot = scatterSpot(seam);
    c += light * bell(edge, 0.027) * (0.14 + 0.48 * spot + 0.19 * melody.y);
    c += light * bell(edge, 0.18) * spot * (0.24 + 0.52 * melody.w + 0.33 * timbre.w);
    // Hit energy drives the length of the displaced slivers. The two
    // samples keep different histories along intersecting fault lines.
    float dt = min(tm.y, 0.06);
    vec2 origin = scatterFocus(kseed.x);
    vec2 push = p * (0.10 + 0.34 * note() + 0.61 * cue.x) + (p - origin) * kickEnv() * 1.42;
    vec2 shard = vec2(sin(f.z * 9.4), cos(f.z * 7.1)) * (0.14 + 0.47 * snapLight());
    float rate = mix(1., bedPath.w, rhythm.w);
    push = push * rate + (p - scatterPath(backingTravel().x + 1.78)) * 0.90 * backingTravel().y;
    shard *= rate;
    vec2 scale = dt / vec2(aspect(), 1.0);
    vec3 old = echoAt(uv - scale * (push + shard), 5.4);
    vec3 split = echoAt(uv - scale * (push - shard), 7.2);
    return max(c, mix(old, split, 0.38));
}

vec3 scatterSharp(vec2 uv, vec3 base) {
    vec2 p = plane(uv);
    vec3 seam;
    vec2 slope;
    vec3 f = scatterFold(p, seam, slope);
    float px = max(0.0007, 0.52 * fwidth(f.x));
    float edge = fineLine(f.x, 0.0028, px) * (0.0048 / (0.0048 + px));
    float py = 0.54 * fwidth(f.y);
    float thread = bell(f.y, 0.0019 + py) * 0.009 / (0.009 + py);
    float glint = 0.5 + 0.5 * cos(9.0 * f.z + 16.0 * p.y + backingDrift().x);
    // Fine cracks branch sideways as pressure travels along the fold.
    float u = .5 + .32 * sin(f.z + p.y * 3.) + .18 * cos(4. * p.x);
    vec3 v = voice(u);
    float span = .016 + .105 * v.y;
    float fault = bell(f.x - span, 0.0021 + px) * bell(f.y, 0.090 + .084 * v.z) * 0.009 / (0.009 + px);
    float tint = motif.x + 0.051 * f.z + 0.091 * p.x;
    vec3 ice = dye(tint + 0.12 * glint);
    vec3 plasma = dye(tint + 0.46);
    vec3 c = ice * (edge * (0.79 + glint + 0.87 * note()) + fault * (0.24 + snapLight()));
    c += plasma * thread * (0.13 + 0.58 * glint + snapLight()) * (0.51 + 0.83 * strike());
    c += vec3(music()) * edge * (0.16 + cue.w * 0.54 * snapLight());
    // The predicted fracture stays a crease until the corresponding hit.
    if (score.y > 0.0) {
        float d = dot(p - scatterFocus(aim.x), vec2(sin(aim.x), cos(aim.x)));
        c += plasma * bell(d + 0.41 * f.x, 0.009 + 0.047 * (1.0 - score.y)) * score.y * score.y;
    }
    // The grooves carry the delayed light from both sides of each cut.
    float cut = smoothstep(.001, .009, f.x) * (1. - smoothstep(span * .7, span, f.x));
    float facets = .5 + .5 * sin(2.4 * f.z + .92 * backingDrift().y);
    vec2 shift = vec2(sin(f.z * 4.), cos(f.z * 3.)) * span / vec2(aspect(), 1.);
    vec3 fracture = texture(prevTex, fbUV(uv + shift)).rgb;
    float response = .08 + .69 * facets + .55 * v.z;
    vec3 under = mix(base, fracture * response, .83 * cut);
    c *= 0.16 + 0.27 * arrange.x;
    c += under * (0.61 + 0.25 * level() + 0.39 * thump());
    c += plasma * cut * (.027 + .31 * v.z) * facets;
    // Reveal the old image deep in the fissure. The bevel alternates
    // between a silver lip and a dark face as the facets glide past.
    float d = abs(seam.x) - seam.z;
    float aa = max(0.00052, 0.53 * fwidth(d));
    float face = smoothstep(-aa, aa, d);
    float bevel = face * (1.0 - smoothstep(0.011, 0.033 + 0.24 * seam.z, d));
    vec3 normal = normalize(vec3(slope, 0.63));
    vec3 key = normalize(vec3(cos(0.62 * backingDrift().y), sin(0.62 * backingDrift().y), 0.68));
    float flash = max(0.0, dot(normal, key));
    float polish = pow(flash, 13.0);
    float spot = scatterSpot(seam);
    float core = fineLine(d, 0.0017, aa) * (0.0039 / (0.0039 + aa));
    float rail = bell(d - 0.018 - 0.22 * seam.z, 0.001 + aa);
    vec3 prism = dye(motif.x + 0.16 * seam.y + 0.32 * step(0.0, seam.x));
    vec3 silver = glintColour(prism);
    c *= 0.56 + 0.42 * arrange.x;
    c += ice * facets * (0.026 + 0.14 * spot) * (0.19 + 0.81 * flash);
    float slit = bell(seam.x, 0.004 + 0.64 * seam.z);
    vec3 cavity = base * 0.073 + fracture * (0.058 + 0.11 * flash);
    cavity += silver * spot * slit * (0.86 + melody.w + 0.67 * timbre.w);
    c = mix(cavity, c, face);
    c *= 1.0 - 0.89 * bevel;
    c += prism * bevel * (0.051 + 0.29 * flash + 0.18 * arrange.z);
    c += silver * bevel * polish * (0.46 + 0.53 * spot + 0.56 * strike());
    c += silver * core * (0.24 + 0.64 * flash + 0.71 * spot + 0.91 * melody.w);
    c += prism * rail * (0.089 + 0.38 * motif.y + 0.41 * timbre.z);
    if (music() > 0.001) {
        int layers = upTo(3);
        for (int j = 0; j < layers; ++j) scatterPane(c, p, 3.0 - float(j));
        int count = upTo(4);
        for (int j = 0; j < count; ++j) {
            scatterFlight(c, p, kseed[j], kicks[j], false);
            scatterFlight(c, p, sseed[j], snares[j], true);
        }
    }
    return c;
}
