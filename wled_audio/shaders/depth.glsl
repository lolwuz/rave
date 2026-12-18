// Undertow. Pull a Julia orbit through a winding current. Only whole
// harmonics of the angle enter the orbit, so there is no seam.
vec2 undertowAxis() {
    float ph = 0.16 * drift.y + fx.z * 6.28 + 0.37 * travel.x;
    return vec2(0.16 * aspect() * sin(ph) + 0.061 * fx.x, 0.148 * cos(1.47 * ph));
}

vec2 undertowRay(vec2 uv) {
    vec2 p = plane(uv) - undertowAxis();
    float bend = 0.68 * travel.x + fx.z * 6.28;
    // Bank into the next turn. The distant eye stays in place under
    // the bend while the walls on the near side sweep past the frame.
    p += p * dot(vec2(0.14 * cos(bend), 0.19 * sin(bend)), p) / (0.76 + length(p));
    return spin2(0.27 * travel.w + 0.41 * motif.z) * p * (1.0 + 0.16 * arrange.w - 0.11 * motif.w);
}

// Coast up to each constriction, then rush through it. Redistribute
// part of the actual camera travel within the beat. Both position and
// speed join across the beat line, even when backing out of the tunnel.
vec2 undertowTravel() {
    float period = .5 * tscale();
    float stride = clamp(.78 * travel.y * period, -.41, .53);
    stride *= cue.z * music() * arrange.x * (1. - .61 * arrange.w);
    float u = min(1., tm.z / .44);
    float advance = u * u * (3. - 2. * u) - tm.z;
    float rate = (6. * u * (1. - u) / .44 - 1.) / period;
    return 1.19 * travel.xy + stride * vec2(advance, rate);
}

// The same winding coordinates drive the Julia field, the raised
// spectrum and its cast shadow. The groove runs along the current.
vec3 undertowOrbit(vec2 p, float position, out vec2 wall, out vec4 current) {
    float r = max(0.002, length(p));
    float t = 0.38 * drift.w + 6.28 * fx.z;
    float logRadius = log(r);
    // Intersection depth of a ray with a cylindrical wall varies as
    // 1 / radius. Soften it near the eye where the ribs crowd together.
    // Keep a little log spacing to preserve the nested Julia details.
    float wallDepth = 0.61 / (r + 0.066);
    float depth = 0.27 * logRadius + 0.73 * (0.68 - wallDepth);
    depth -= position + 0.23 * travel.w + 0.13 * flex.x - 0.31 * flex.w;
    float a = atan(p.y, p.x + 0.00001) + 0.52 * t;
    // The lead emerges at the eye. Each note bends the current farther
    // out as it ages. A returning bass line heaves the wall beneath it.
    float lag = smoothstep(0.056, 0.96, r);
    float lead = leadAt(1.48 * lag);
    float surge = bell(r - 1.25 * (1.0 - arrange.y), 0.071 + 0.14 * r) * smoothstep(0.0, 0.18, arrange.y);
    // Let one rim settle just inside the frame on the beat. It catches
    // the light, then releases as the current surges through it.
    float path = 1.18 * wallDepth - 1.47 + .068 * sin(3. * a + lead);
    float approach = smoothstep(.13, 1., tm.z);
    float landing = smoothstep(.66, 1., tm.z) + 1. - smoothstep(0., .26, tm.z);
    float throat = bell(fract(path + approach + .5) - .5, .106) * smoothstep(.09, .29, r);
    throat *= cue.z * music() * (.07 + .71 * arrange.x + .24 * motif.w + .27 * arrange.y)
            * (1. - .67 * arrange.w) * (.47 + .84 * landing);
    depth -= 0.095 * surge + .064 * throat;
    float flow = 4.7 * depth + 0.76 * sin(2.0 * a + depth);
    float coil = a + 1.14 * depth + (0.36 + 0.85 * motif.x) * logRadius + 6.28 * motif.x;
    // Strummed ridges wind around the eye. A lead pulls the coil
    // toward one side while the piano sends rings down the bore.
    vec4 part = playing();
    lead += .38 * soloLift() * (1. - lag) + .19 * backingParts.x;
    coil += .64 * rootTurn() + .35 * part.x * sin(3.*a + flow) + .38 * part.z;
    coil += 0.91 * lead + 0.11 * sin(flow);
    current = vec4((fract(coil / (2.0 * PI) + 0.5) - 0.5) * 2.0 * PI, flow, surge, throat);
    // Apply changing curvature to local distance only. Multiplying the
    // accumulated travel by it would spin faster with each passing minute.
    float twist = a + 0.71 * depth + 0.47 * (score.w - 0.5) * logRadius + 0.13 * sin(2.0 * a + depth * 2.1);
    twist += 0.18 * lead + 0.19 * (motif.x - 0.5);
    float wave = 4.7 * depth + (0.46 + 0.34 * motif.w + 0.21 * flex.x) * sin(3.0 * twist - 0.29 * drift.y);
    twist += .13 * (part.w - part.x) + .12 * rootTurn() + .25 * spot.x;
    wave += .38 * part.y * cos(flow) + .33 * voicing.w + .29 * lowPart() + .15 * drumPart();
    wall.x = (twist + 0.046 * sin(wave)) / (2.0 * PI);
    wall.y = wave / PI + 0.039 * cos(5.0 * twist + t);
    float scale = 0.96 + 0.22 * cos(wave) + 0.066 * sin(2.0 * a - 0.49 * drift.z);
    vec2 z = vec2(cos(twist), sin(twist)) * scale;
    vec2 seed = vec2(-0.67 + 0.14 * cos(t) - 0.071 * flex.y,
                     0.25 + 0.19 * sin(0.81 * t) + 0.073 * flex.z);
    // Trap the orbit where it grazes a curved caustic. Fade escaping
    // paths gradually to keep the fine fringe separate from the core.
    float vein = 1.0, lace = 1.0, density = 0.0, activeWeight = 1.0;
    for (int j = 0; j < 5; ++j) {
        float e = dot(z, z);
        float weight = activeWeight * (1.0 - 0.087 * float(j));
        vein = min(vein, abs(e - 0.72) + 0.069 * (1.0 - weight));
        lace = min(lace, abs(z.y - 0.26 * z.x * z.x + 0.14) + 0.033 * (1.0 - weight));
        density += weight / (1.0 + 1.73 * e);
        activeWeight *= 1.0 - smoothstep(1.41, 3.91, e);
        z = vec2(z.x * z.x - z.y * z.y, 2.0 * z.x * z.y) * min(1.0, 3.0 / max(e, 0.01)) + seed;
    }
    return vec3(vein, lace, density);
}

// Low notes climb one side and treble the other, in a continuous loop
// around each fold. The nearer crests replay progressively older sound.
vec4 undertowRidge(vec2 wall, float r) {
    float bin = abs(fract(wall.x) * 2.0 - 1.0);
    vec3 v = voice(bin);
    float lag = smoothstep(0.12, 0.97, r);
    float past = spectrumAt(bin, 1.3 * lag * tscale());
    float h = mix(v.x, past, lag * 0.59);
    // Kicks throw a crest out of the eye. A snare splits the flutes
    // lengthwise, opening two opposite banks even between beats.
    float front = bell(r - .18 - 2.54 * ages.x / tscale(), .086 + .072 * r) * rhythm.y;
    float seam = abs(sin(2. * PI * wall.x + 6.28 * motif.x));
    float split = bell(seam - .072 - 4.2 * ages2.x / tscale(), .16) * snareEnv();
    float support = .19 + .81 * max(arrange.x, arrange.y);
    float drum = (front + 1.38 * split * keyCol.a) * music() * support;
    float height = 0.091 + 0.061 * arrange.x + 0.21 * h + 0.091 * drum;
    float cap = height + 0.028 + 0.17 * max(0.0, v.y - v.x);
    return vec4(height, cap, drum + 0.71 * v.z, drum);
}

// A ribbon in the hollow of the whirlpool, just inside the raised
// spectrum. The water rolls over a lit edge into a fan of fine threads.
// The opposite bank picks up the colour on a reprise.
vec3 undertowStream(vec3 current, bool fine) {
    float d = current.x;
    float crest = 0.5 + 0.5 * sin(current.y);
    float span = 0.16 + 0.16 * timbre.y + 0.14 * current.z + 0.08 * crest;
    float returnEdge = PI - abs(d);
    float power = 0.93 - 0.42 * arrange.x + 0.47 * melody.y + 0.79 * melody.w + 0.65 * current.z;
    vec3 pearl = dye(motif.x + 0.14 * crest);
    vec3 surf = dye(motif.x + 0.42 - 0.081 * crest);
    if (!fine) {
        float glow = bell(d - 0.28 * span, span);
        float wake = bell(returnEdge, 0.23) * (0.27 * motif.y + 0.21 * arrange.z);
        return power * (pearl * (0.23 * glow + 0.44 * bell(d, 0.064)) + surf * wake);
    }
    float px = 0.54 * fwidth(d);
    float lip = bell(d, 0.011 + px) * 0.017 / (0.017 + px);
    float back = bell(returnEdge, 0.016 + fwidth(returnEdge)) * (0.62 * motif.y + 0.54 * arrange.z);
    float thread = d * (10.0 + 3.0 * crest) + 0.29 * sin(2.1 * current.y - drift.z);
    float hairs = bell(fract(thread) - 0.5, 0.089) * (1.0 - smoothstep(0.15, 0.48, fwidth(thread)));
    hairs *= smoothstep(-0.02, 0.07, d) * bell(d, span);
    vec3 ice = glintColour(pearl);
    return power * (ice * lip * (1.08 + 0.62 * crest) + surf * (back + hairs * (0.42 + 0.82 * timbre.z)));
}

vec3 undertowLight(vec2 uv) {
    vec2 p = undertowRay(uv);
    float r = length(p);
    vec2 wall;
    vec4 current;
    vec2 motion = undertowTravel();
    vec3 orbit = undertowOrbit(p, motion.x, wall, current);
    float depth = log(max(0.002, r));
    float u = motif.x + 0.069 * orbit.z + 0.083 * depth;
    float fog = bell(orbit.x, 0.087);
    float lace = bell(orbit.y, 0.071);
    float light = 0.38 + 0.38 * level() + 0.25 * aim.w + 0.61 * thump();
    vec3 c = dye(u) * fog * (0.32 + 0.19 * sin(2.9 * orbit.z + 0.48 * drift.z));
    c += dye(u + 0.39) * lace * (0.13 + 0.21 * note() + 0.29 * snapLight());
    vec4 rim = undertowRidge(wall, r);
    float d = fract(wall.y) - 0.27;
    float shade = bell(d - rim.x + 0.12, 0.11);
    float glow = bell(d - rim.x, 0.061);
    float crest = 0.50 + 0.50 * cos(12.0 * PI * wall.x + drift.z);
    c *= 0.091 + 0.20 * arrange.x + 0.13 * timbre.w;
    c += undertowStream(current.xyz, false);
    c *= 1.0 - (0.53 + 0.28 * arrange.x) * shade;
    c += dye(motif.x + wall.x) * (glow * (0.064 + 0.13 * crest * arrange.x + 0.24 * rim.z + 0.31 * current.z)
                               + current.w * (.08 + .23 * crest) + rim.w * (.16 + .28 * crest));
    // Convert the signed displacement back to screen space. A given
    // stretch of wall moves much faster when it reaches the foreground.
    float dt = min(tm.y, 0.06);
    float zoom = motion.y / (0.27 + 0.445 * r / ((r + 0.066) * (r + 0.066)));
    zoom += 0.37 * thump() + 0.38 * cue.x;
    vec2 ray = plane(uv) - undertowAxis();
    vec2 old = spin2(dt * (0.21 + 0.15 * sin(3.8 * r - drift.w))) * ray * exp(-dt * zoom);
    vec2 back = uv + (old - ray) / vec2(aspect(), 1.0);
    return max(c * light, echoAt(back, 5.2 + 1.2 * travel.z)) * smoothstep(0.012, 0.148, r);
}

// Back-light a fluted shell from the open end. Compute the slopes
// along and around the tunnel in local coordinates. Spectrum history
// moves the folds but its discrete rows never enter the derivatives.
vec3 undertowShell(vec2 p, vec2 wall, float r, vec3 rim, vec3 film) {
    float roll = 2.0 * PI * (wall.y - 0.27 - rim.x);
    float angle = 2.0 * PI * wall.x;
    float flute = cos(12.0 * angle + 0.34 * sin(roll));
    float slope = -0.086 * sin(roll) + 0.014 * 0.34 * flute * cos(roll);
    float bend = 0.46 + 0.34 * motif.w + 0.21 * flex.x;
    float twist = 6.0 * bend * cos(3.0 * angle - 0.29 * drift.y);
    vec2 inward = -p / max(r, 0.004);
    vec2 across = vec2(inward.y, -inward.x);
    vec2 relief = inward * (1.0 + 9.4 * slope) - across * (twist * slope + 0.168 * flute);
    vec3 normal = normalize(vec3(relief, 0.54));
    float t = 0.31 * drift.y + 6.28 * motif.x;
    vec2 swing = vec2(cos(t), sin(t));
    vec3 key = normalize(vec3(inward + 0.51 * swing, -0.31));
    vec3 halfVector = normalize(key + vec3(0.0, 0.0, 1.0));
    float diffuse = max(0.0, dot(normal, key));
    float gloss = pow(max(0.0, dot(normal, halfVector)), 21.0);
    float rake = 0.54 + 0.46 * dot(inward, swing);
    float shade = 0.17 + 0.83 * smoothstep(-0.74, 0.87, sin(roll + 0.64));
    vec3 shell = film * (0.024 + 0.19 * diffuse * (0.37 + 0.63 * rake));
    shell += glintColour(film) * gloss * (0.11 + 0.28 * rake + 0.15 * rim.z + 0.17 * timbre.z);
    return shell * shade;
}

vec3 undertowSharp(vec2 uv, vec3 base) {
    vec2 p = undertowRay(uv);
    float r = length(p);
    vec2 wall;
    vec4 current;
    vec2 motion = undertowTravel();
    vec3 orbit = undertowOrbit(p, motion.x, wall, current);
    float u = motif.x + 0.069 * orbit.z + 0.083 * log(max(0.002, r));
    vec2 aa = 0.45 * fwidth(orbit.xy);
    float lip = fineLine(orbit.x - 0.035, 0.007, aa.x) * (0.012 / (0.012 + aa.x));
    float vein = fineLine(orbit.y - 0.018, 0.003, aa.y) * (0.008 / (0.008 + aa.y));
    float thread = orbit.z * 5.37 + 0.44 * sin(15.0 * orbit.y + drift.z);
    float hairs = bell(fract(thread) - 0.5, 0.087) * (1.0 - smoothstep(0.13, 0.51, fwidth(thread)));
    float focus = smoothstep(0.019, 0.16, r) * (0.61 + 0.39 * level());
    float glint = 0.5 + 0.5 * cos(4.5 * orbit.z - 0.51 * drift.x);
    vec3 c = dye(u + 0.07) * lip * (0.51 + 0.84 * glint + 0.44 * note());
    c += dye(u + 0.41) * (vein * (0.65 + 0.77 * snapLight()) + 0.27 * hairs * bell(orbit.x, 0.13));
    c += vec3(music()) * lip * vein * (0.36 + 0.66 * strike());
    c *= 0.041 + 0.12 * arrange.x + 0.21 * snapLight();
    c += undertowStream(current.xyz, true);
    // Undercut the near edge of a fold. The retained peak separates
    // from the live lip as a fine luminous thread when its note dies.
    vec4 rim = undertowRidge(wall, r);
    float d = fract(wall.y) - 0.27;
    float px = clamp(fwidth(wall.y) * 0.53, 0.001, 0.081);
    float face = smoothstep(-px, px, d) * (1.0 - smoothstep(rim.x - px, rim.x + px, d));
    float cell = abs(fract(wall.x * 48.0) - 0.5);
    float rib = smoothstep(0.045, 0.22, cell);
    float crest = fineLine(d - rim.x, 0.010, px) * 0.018 / (0.018 + px);
    float peak = fineLine(d - rim.y, 0.005, px) * 0.010 / (0.010 + px);
    float shine = 0.5 + 0.5 * cos(12.0 * PI * wall.x + drift.z);
    float depth = smoothstep(0.031, 0.22, r) * (1.0 - smoothstep(0.034, 0.081, px));
    vec3 film = dye(motif.x + wall.x);
    vec3 surface = base * (0.72 + 0.31 * thump()) + c * focus;
    surface += undertowShell(p, wall, r, rim.xyz, film) * (0.28 + 0.72 * depth);
    float bevel = smoothstep(0.0, rim.x, d);
    surface *= 1.0 - (0.54 + 0.24 * arrange.x) * depth * face;
    surface += film * depth * (face * rib * bevel * (0.039 + 0.15 * shine + 0.17 * timbre.w)
             + crest * (0.17 + 0.23 * arrange.x + 0.76 * rim.z + 0.61 * current.z));
    vec3 silver = glintColour(film);
    surface += silver * peak * rib * depth * (0.19 + 0.47 * strike());
    surface += silver * current.w * current.w * depth * (rib * (.14 + .26 * shine) + .61 * crest);
    surface += silver * rim.w * depth * rib * (.12 + .49 * face);
    // Loose splinters lie inside the wall. Their flight visibly
    // stretches past the viewer during an acceleration.
    float lane = atan(p.y, p.x + 0.00001) * (81.0 / PI);
    float seed = hash12(vec2(mod(floor(lane), 162.0), fx.z + 0.37));
    float flight = 0.31 / max(0.03, r) + .983 * motion.x + 7.0 * seed;
    float spark = bell(fract(lane) - 0.5, 0.049 + 0.055 * seed)
                * bell(fract(flight) - 0.5, 0.016 + 0.044 * thump() + 0.033 * cue.x + .019 * abs(motion.y));
    surface += silver * spark * smoothstep(0.59, 0.94, seed)
             * smoothstep(0.16, 0.41, r) * (0.14 + 0.58 * timbre.z + 0.81 * snapLight());
    // Atmospheric perspective merges the last folds into a pool of
    // light. The opening narrows before a return, then widens on bass.
    float opening = 0.027 + 0.027 * motif.w + 0.016 * timbre.w - 0.012 * arrange.w;
    vec3 source = dye(motif.x + 0.24 * melody.x * melody.y);
    float fog = bell(r, 0.087 + 1.57 * opening);
    vec3 light = source * fog * (0.21 + 0.29 * melody.y + 0.21 * arrange.y);
    light += glintColour(source) * bell(r, opening) * (0.91 + 0.77 * melody.w + 0.45 * thump());
    // A sparse passage recedes towards the eye. Keep the distant
    // lead lit as the outer ribs fall away, even over sustained vocals.
    float backing = smoothstep(.35, .91, arrange.x) * (.35 + .65 * smoothstep(.08, .36, timbre.x));
    float body = max(arrange.y, backing);
    surface *= mix(1., .35 + .5 * body + .15 * (1. - smoothstep(.15, .55, r)), music());
    return surface * (1.0 - 0.94 * fog) + light;
}

// Interference. Two families of curved lines slide through one another.
// Their phase difference is the slow, broad moire pattern. Retaining
// that term analytically keeps the pattern visible on small screens.
// Look obliquely along a rolling fabric. Trace each sightline to the
// sheet, correcting its depth twice for the height of the swells.
// The signed camera position is longitudinal distance on the sheet.
const float MOIRE_PITCH = 1.36;
const float MOIRE_SPEED = 0.39;

vec2 moireRay(vec2 p) {
    float bank = 0.12 * sin(0.73 * backingTravel().x + fx.z * 6.28) + 0.065 * travel.w * backingMotion() + 0.17 * motif.z;
    return spin2(bank) * p;
}

vec2 fringePhase(vec2 p, out float distance, out vec2 pleat) {
    float backing = backingMotion();
    vec4 flow = backingDrift();
    float t = 0.31 * flow.w + 6.28 * fx.z;
    vec2 ray = moireRay(p);
    float camera = MOIRE_SPEED * backingTravel().x;
    float altitude = 0.97 - 0.14 * travel.w * backing - 0.12 * travel.z + 0.12 * arrange.w;
    // Ease into the horizon even when the bank carries a corner of
    // an ultrawide display past it.
    float horizon = max(0.0, 1.0 - MOIRE_PITCH * ray.y);
    float pitch = 1.03 * inversesqrt(horizon * horizon + 0.10);
    distance = altitude * pitch;
    // Sample the melody along the unperturbed sightline so raising
    // the fabric can't change which part of the phrase is under it.
    // A transverse swell runs from the horizon towards the viewer
    // when the bass comes back in.
    float lead = leadAt(1.48 * (1.0 - smoothstep(0.58, 1.77, distance)));
    float centre = 0.24 * lead + 0.18 * sin(2.9 * (ray.y * distance + camera) + 6.28 * motif.x);
    pleat.y = bell(ray.y - 1.28 * arrange.y + 0.65, 0.12) * smoothstep(0.0, 0.19, arrange.y);
    float height = 0.074 + 0.051 * melody.y + 0.037 * melody.w * backing;
    // A solo raises one wandering rib. Sustained parts spread the
    // two lenses, attacks slide the crossing threads against each other.
    vec4 part = playing();
    centre += .18 * spot.y + .094 * spot.z;
    height += .079 * spot.x + .027 * backingParts.x;
    for (int j = 0; j < 2; ++j) {
        vec2 point = ray * distance;
        float swell = sin(3.6 * (point.y + camera) + 0.83 * sin(3.4 * point.x + t));
        float lift = (0.117 + 0.044 * flex.x) * swell + 0.059 * cos(4.3 * point.x - t);
        // The large folds settle into one raised thread under a solo.
        // A returning bass line unrolls the front of the fabric first.
        lift *= .35 + .65 * backing;
        lift += height * bell(point.x - centre, 0.16) + 0.11 * pleat.y;
        distance = (altitude - lift) * pitch;
    }
    // Bank into successive pairs of lenses. A sine keeps the centres
    // recurring without wrapping a line discontinuously at a tile edge.
    p = ray * distance;
    pleat.x = p.x - centre;
    p.y = 0.72 * sin(1.39 * (p.y + camera));
    p.x += 0.14 * sin(2.07 * camera + fx.z * 6.28);
    p = spin2(0.17 * sin(t) + 0.91 * (score.w - 0.5) + 0.69 * (motif.x - 0.5)) * p;
    p *= 1.0 + 0.11 * flex.w - 0.031 * flex.x - 0.023 * cue.x;
    vec2 q = p + 0.056 * sin(4.8 * p.yx + vec2(t, 0.43 * flow.y));
    q += (0.008 + 0.025 * flex.x * backing) * cos(8.7 * q + vec2(0.45 * flow.x, -t));
    // The acoustic lenses move independently in a slowly turning field.
    vec2 offset = vec2(0.099 * cos(0.41 * flow.x), 0.066 * sin(t * 0.85));
    offset *= 0.53 + 0.34 * motif.w + 0.12 * timbre.x;
    // Stretch the two weaves together on the beat. Keep them taut
    // through a build, then spread the lenses apart on the return.
    float pull = cue.z * music() * smoothstep(.065, .5, abs(tm.z - .5));
    float tension = mix(pull * backing, 1., .72 * arrange.w);
    offset *= (.28 + .72 * backing) * (1. - .29 * tension + .34 * arrange.y);
    // The snare slides one set of fibres past the other. The kick
    // pushes across the grain instead, even between beats.
    offset.x += .005 * snareEnv() * backing * music();
    offset += .011 * voicing.xy + .005 * vec2(voicing.z, voicing.w);
    offset += .012 * vec2(part.x - part.z, part.y - part.w) + .006 * spot.x * vec2(1., -1.);
    vec2 front = q + offset;
    vec2 rear = q - offset;
    float a = length(front * vec2(0.82, 1.21));
    float b = length(rear * vec2(0.93, 1.06));
    float pulse = backing * (0.28 * flex.x + .17 * kickEnv() * music()) * cos(9.7 * a)
                + 0.21 * flex.y * sin(11.9 * b);
    float fold = sin(6.7 * q.x + 1.27 * cos(5.5 * q.y + t) + 0.53 * flow.y);
    vec2 phase = vec2(39.0 * a - 1.10 * flow.x + pulse,
                      39.0 * b - 0.91 * flow.y + fold * (0.19 + 0.29 * aim.w) - pulse);
    // Pin nearby crossings to the same thread. Fade the correction
    // before the nearest thread changes so a long song never skips.
    float gap = fract(phase.x - phase.y + .5) - .5;
    tension += (.14 * lowPart() + .23 * drumPart()) * (1.-tension);
    float tie = gap * (1. - smoothstep(.20, .5, abs(gap)));
    return phase + vec2(-.5, .5) * tie * tension;
}

// Build a low relief under the fine ruled lines. The front layer flexes
// with the sound now, the lower layer carries the previous beat past it.
// The backbeat chases the intersections instead of lifting both sheets.
vec3 moireRelief(vec2 phase, float slow, out vec2 slope) {
    vec4 flow = backingDrift();
    float u = (phase.x + phase.y) * 0.018;
    float bin = abs(fract(u) * 2.0 - 1.0);
    vec3 v = voice(bin);
    float memory = spectrumAt(bin, (0.25 + 0.36 * bin) * tscale());
    vec2 axis = vec2(0.73, 0.27);
    float ridge = dot(phase, axis) - 0.21 * flow.y;
    float crest = 0.5 + 0.5 * cos(ridge);
    // The carrier phases roll forever. Remove their travel before
    // measuring the distance of each new snare from the optical centre.
    float radius = u + (1.10 * flow.x + 0.91 * flow.y) * 0.018;
    float glide = bell(radius - 1.34 * ages2.x / tscale(), 0.072) * exp(-1.9 * ages2.x);
    float lift = 0.012 + 0.014 * v.x + 0.007 * thump();
    float under = 0.026 + 0.027 * memory + 0.018 * glide;
    // Differentiate the wave rather than adjacent highlights. This
    // preserves a smooth reflection even on narrow, fast-moving crests.
    float diff = phase.x - phase.y;
    slope = -0.5 * sin(ridge) * under * axis
          - PI * sin(diff * 2.0 * PI) * lift * vec2(1.0, -1.0);
    return vec3(slow * lift + crest * under, glide + 0.64 * v.z, v.y);
}

// A raised pleat catches the light on one side and shelters the other.
// Let the surrounding weave fall away during a solo. On the reprise
// the second family of lines picks up a matching glint on the far lip.
float moireShade(vec2 pleat) {
    float top = bell(pleat.x, 0.24 + 0.26 * motif.w);
    float shadow = bell(pleat.x - 0.18, 0.107);
    float fill = 0.11 + 0.44 * arrange.x + 0.36 * pleat.y;
    return (fill + top * (1.15 - fill)) * (1.0 - 0.78 * shadow);
}

vec3 moireLight(vec2 uv) {
    vec2 p = plane(uv);
    float distance;
    vec2 pleat;
    vec2 phase = fringePhase(p, distance, pleat);
    float diff = phase.x - phase.y;
    float beat = 0.5 + 0.5 * cos(2.0 * PI * diff);
    float width = 1.0 - smoothstep(0.16, 0.63, fwidth(diff));
    float field = mix(0.27, beat * beat, width);
    vec2 slope;
    vec3 ridge = moireRelief(phase, beat, slope);
    float u = motif.x + 0.18 * p.y + 0.16 * cos(3.9 * pleat.x);
    vec3 c = dye(u) * field * (0.091 + 0.097 * level() + 0.16 * thump());
    c += dye(u + 0.43) * (1.0 - beat) * (0.024 + 0.049 * snapLight());
    // A soft underglow travels through the ridges behind the sharp
    // highlight. Let the troughs go dark so neighbouring folds separate.
    c *= 0.37 + 0.66 * smoothstep(0.0, 0.041, ridge.x);
    c += dye(u + 0.21) * (0.06 + 0.23 * ridge.y) * smoothstep(0.023, 0.058, ridge.x);
    c *= moireShade(pleat) * 0.49;
    vec3 silk = dye(motif.x + 0.16 * distance);
    c += silk * bell(pleat.x + 0.036, 0.079) * (0.094 + 0.12 * field + 0.17 * melody.w);
    float pulse = 0.12 * note() + 0.29 * thump() - 0.13 * song.z;
    // Undo the roll to carry the previous frame along the sightline.
    vec2 along = moireRay(vec2(1.0, 0.0)).yx;
    vec2 velocity = (vec2(-p.y, p.x) * 0.15 + p * pulse) * backingMotion();
    velocity += (MOIRE_PITCH * p - along) * (MOIRE_SPEED * backingTravel().y / distance);
    vec2 back = uv - min(tm.y, 0.06) * velocity / vec2(aspect(), 1.0);
    return max(c, echoAt(back, 6.1 + 1.2 * travel.z));
}

vec3 moireSharp(vec2 uv, vec3 base) {
    vec2 p = plane(uv);
    float distance;
    vec2 pleat;
    vec2 phase = fringePhase(p, distance, pleat);
    vec2 px = fwidth(phase);
    vec2 contrast = 1.0 - smoothstep(vec2(0.17), vec2(0.62), px);
    vec2 angle = phase * (2.0 * PI);
    // Evaluate the crossings directly where resolved. At a distance
    // integrate over the fast carrier but preserve the slow beat term.
    vec2 line = 0.5 + 0.5 * contrast * cos(angle);
    float diff = phase.x - phase.y;
    float slow = 0.5 + 0.5 * cos(diff * 2.0 * PI) * (1.0 - smoothstep(0.17, 0.57, fwidth(diff)));
    float weave = line.x * line.y + (1.0 - min(contrast.x, contrast.y)) * (slow - 0.5) * 0.25;
    float u = motif.x + 0.18 * p.y + 0.16 * cos(3.9 * pleat.x);
    float hold = 0.5 + 0.5 * sin(diff * 1.43 + 0.79 * backingDrift().y);
    float peak = weave * weave * (0.58 + 0.42 * hold);
    float lace = (1.0 - line.x) * (1.0 - line.y) * slow * slow;
    float fringe = abs(line.x - line.y) * (1.0 - slow);
    vec3 yarn = dye(u);
    vec3 c = yarn * peak * (0.34 + 0.48 * note() + 0.45 * aim.w);
    c += dye(u + 0.23) * lace * (0.13 + 0.24 * score.x + 0.28 * snapLight());
    c += dye(u + 0.42) * fringe * fringe * (0.071 + 0.11 * hold + 0.13 * strike());
    // Orient two moving reflections with the local surface, including
    // the tiny ridges on each strand that are visible at this resolution.
    vec2 slope;
    vec3 ridge = moireRelief(phase, slow, slope);
    slope -= 0.00052 * PI * contrast * sin(angle);
    vec2 grad = vec2(dot(slope, dFdx(phase)), dot(slope, dFdy(phase))) * res.y;
    vec2 swell = vec2(dFdx(distance), dFdy(distance)) * res.y;
    vec3 n = normalize(vec3(-0.49 * grad - 0.39 * swell, 1.0));
    float az = 0.29 * backingDrift().y + 6.28 * motif.x;
    vec3 key = normalize(vec3(cos(az), sin(az), 0.72));
    vec3 halfVector = normalize(key + vec3(0.0, 0.0, 1.0));
    float diffuse = max(0.0, dot(n, key));
    // Broaden sub-pixel reflections where both line families crowd
    // together. Conserve their energy instead of leaving flashing dots.
    float width = fwidth(diff);
    float focus = 1.0 / (1.0 + 148.0 * width * width);
    float gloss = detailScale() * focus;
    float polish = pow(max(0.0, dot(n, halfVector)), 2.0 + (17.0 + 6.0 * gloss) * focus)
                 * focus * (1. + .17 * gloss);
    float rim = pow(max(0.0, 1.0 - n.z), 2.0);
    float bright = 0.21 + 0.79 * smoothstep(0.003, 0.053, ridge.x);
    c *= bright * (0.23 + 1.16 * diffuse + 0.39 * ridge.y);
    vec3 pearl = glintColour(yarn);
    c += yarn * (0.038 + 0.19 * diffuse * bright);
    c += pearl * polish * (0.31 + 0.54 * ridge.z + 0.68 * ridge.y) * (0.35 + 0.65 * line.x);
    c += dye(u + 0.39) * rim * slow * (0.16 + 0.37 * hatEnv() + 0.49 * ridge.y);
    // At close range a narrow specular thread runs through each broad
    // strand. It disappears before the strand itself goes sub-pixel.
    vec2 filament = line * line;
    filament *= filament;
    filament *= filament;
    filament *= filament * contrast;
    // Focus the close threads only where both edges fit on screen.
    vec2 resolved = 1. - smoothstep(vec2(.025), vec2(.09), px);
    filament *= 1. + detailScale() * resolved * (1.41 * filament - 1.);
    // A silk thread reflects across its axis. Build the actual tangent
    // on the rolled sheet so the highlight sweeps around each fold.
    vec3 tangent = cross(n, vec3(dFdx(phase.x), dFdy(phase.x), 0.0));
    tangent *= inversesqrt(max(1.e-10, dot(tangent, tangent)));
    float along = dot(tangent, halfVector);
    float sheen = pow(max(0.0, 1.0 - along * along), 11.0) * focus;
    float satin = mix(filament.x, filament.y, line.y) * (0.23 + 0.77 * diffuse);
    c += pearl * satin * (0.18 + 0.41 * timbre.z + 0.31 * hatEnv() + 0.61 * sheen);
    c += pearl * sheen * bright * (0.026 + 0.18 * line.x) * (0.57 + 0.6 * ridge.z);
    c *= moireShade(pleat);
    // Crossings catch two grazing reflections. Sample the filtered
    // carriers so a distant reflection blends into a continuous sheen.
    float glint = bell(pleat.x + 0.046, 0.037) * (0.31 + 0.69 * line.x);
    float reverse = bell(pleat.x - 0.069, 0.017) * (0.42 + 0.58 * line.y);
    vec3 silk = glintColour(dye(motif.x + 0.16 * distance));
    float flare = 0.39 + 0.54 * melody.y + 0.62 * melody.w + 0.72 * pleat.y;
    c += silk * glint * flare * (0.31 + 0.72 * slow + 0.45 * timbre.z * line.y);
    c += pearl * reverse * (0.16 + 0.56 * motif.y + 0.41 * arrange.z);
    float haze = smoothstep(1.22, 2.43, distance);
    float shade = 1.06 - 0.26 * smoothstep(0.88, 2.05, distance) - 0.50 * haze;
    return base * (0.37 + 0.51 * bright) * (1.0 - 0.61 * haze) + yarn * 0.061 * haze
         + c * shade * (0.69 + 0.31 * level() + 0.45 * thump() + 0.45 * cue.x);
}
