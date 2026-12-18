// Culture. Evolve two reacting concentrations (red and green) in an
// advected stream. Blue is a moving, porous source of fresh material.
// The concentrations stay in [0,1] even on the 8-bit fallback target.
// One octave of travel doubles the apparent size. Seed neighbouring
// magnifications independently and bring each into focus as it passes.
float cultureFocus(float octave) {
    return 1.0 - smoothstep(0.06, 1.5, abs(octave - 0.5));
}
vec2 cultureAxis(float distanceZ) {
    return vec2(0.123 * sin(0.73 * distanceZ + fx.z * 6.28), 0.075 * cos(0.91 * distanceZ));
}

// On a snare the nucleus divides along the colony's axis. Use the same
// two centres for the chemistry, the luminous cores and the outer wall.
vec3 cultureCells(vec2 local) {
    // Let a roll hold the daughters apart between strokes.
    vec4 age = snares / tscale();
    vec4 arcs = smoothstep(.0, .14, age) * (1. - smoothstep(.22, .76, age));
    float split = max(max(arcs.x, arcs.y), max(arcs.z, arcs.w));
    split *= music() * (.09 + .91 * backingMotion()) * (1. - .74 * arrange.w);
    vec2 p = spin2(.41 * sin(.22 * backingDrift().w) + .46 * motif.z) * local;
    // Keys bud a second nucleus, a solo draws both back together.
    vec4 part = playing();
    split = mix(split, 1., .39 * part.y) * (1. - .82 * spot.x);
    p = spin2(.39 * rootTurn() + .27 * part.w) * p;
    p.y -= .072 * leadAt(1.5 * abs(p.x)) + .11 * soloLift();
    p.y += .041 * part.x * sin(16. * p.x + drift.y);
    return vec3(abs(p.x) - .36 * split, p.y, split);
}

// Several lobes grow from the same nucleus. Their orientation and
// branching pattern recur with the section. A pulse reaches the outer
// branches later, taking the long way around dense pockets of tissue.
vec4 culturePulse(vec2 local, float pores, vec3 cells) {
    vec2 p = spin2(3.14 * motif.x + .39 * motif.z) * local;
    p.y -= .16 * leadAt(1.61 * length(p));
    p.x += .093 * sin(7.7 * p.y + .37 * backingDrift().y) + .21 * (pores - .5);
    float r = length(p);
    float u = p.x * inversesqrt(dot(p, p) + .0014);
    float branch = u * (4. * u * u - 3.);
    float lobes = mix(branch, 2. * branch * branch - 1., .49 * motif.y);
    float path = r * (1. - .32 * lobes + .45 * (pores - .5));
    float core = bell(path, .21 + .11 * motif.w - .08 * arrange.w);
    core = mix(core, bell(length(cells.xy), .15), cells.z);
    float vein = bell(branch + 1.31 * (pores - .5), .21 + .17 * core);
    float pressure = rhythm.y * (.12 + .88 * backingMotion());
    float kick = pressure * bell(path - 1.54 * ages.x / tscale(), .097);
    float bloom = arrange.y * bell(path - 1.53 * (1. - arrange.y), .18);
    // Plant a new colony on a different part of the membrane on each
    // kick. Older colonies keep evolving in the reaction texture.
    float age = ages.x / tscale();
    vec2 seed = vec2(cos(kseed.x), sin(kseed.x)) * (.11 + .115 * motif.w);
    float bud = pressure * bell(length(local - seed), .046 + .29 * min(.4, age));
    bud *= 1. - smoothstep(.04, .36, age);
    return vec4(core, vein, kick + 1.69 * bloom, bud);
}
float culturePores(vec2 point, float zoom, float t) {
    vec2 sampleSum = vec2(0.0);
    for (int i = 0; i < 3; ++i) {
        float octave = float(i) - fract(zoom);
        float depth = floor(zoom) + float(i);
        // The large and fine layers turn at different speeds, like
        // successive translucent membranes beneath the microscope.
        vec2 q = spin2(0.12 * t + depth * 2.4) * point * exp2(octave);
        q += vec2(2.7, 3.8) * depth + vec2(.09, .08) * backingDrift().yx;
        float field = 0.74 * vnoise(q) + 0.26 * vnoise(2.07 * q.yx - t);
        sampleSum += cultureFocus(octave) * vec2(field, 1.0);
    }
    return sampleSum.x / sampleSum.y;
}

vec3 cultureLight(vec2 uv) {
    vec2 p = plane(uv);
    vec2 flight = backingTravel().xy;
    float zoom = flight.x * 1.16;
    vec2 local = p - cultureAxis(flight.x);
    float t = backingDrift().w * 0.21 + fx.z * 6.28;
    float dt = min(tm.y, 0.05);
    float support = backingMotion();
    vec2 eddy = vec2(sin(6.7 * p.y + t + cos(4.0 * p.x)),
                     cos(5.2 * p.x - t + sin(3.1 * p.y)));
    float surge = bell(length(p) - ages.x * 2.0 / tscale(), 0.15) * rhythm.y;
    vec2 flow = 0.058 * eddy + vec2(0.063 * mix(fx2.x, fx2.y, uv.x), 0.027 * fx.x);
    flow += p * (0.53 * surge - 0.19 * song.z + 0.33 * cue.x);
    flow += local * (0.73 * timbre.w - 0.38 * arrange.w);
    // Transport the chemistry with the lens. During a retreat the edges
    // come from the new layer instead of stretching the last texel.
    float delta = dt * flight.y;
    vec2 back = cultureAxis(flight.x - delta) + (local - dt * motionRate() * support * flow) * exp2(-1.16 * delta);
    vec2 src = 0.5 + back / vec2(aspect(), 1.0);
    float keep = fluidHistory(uv, src) * exp(-1.26 * abs(delta));
    src = fbUV(src);
    vec3 last = texture(prevTex, src).rgb;

    // Sample the Laplacian in picture heights. Use neighbouring texels
    // at low resolutions so diffusion still works in a small preview.
    vec2 ds = max(vec2(1.0) / res.zw, vec2(1.0 / aspect(), 1.0) * 0.0032);
    vec2 dx = vec2(ds.x, 0.0), dy = vec2(0.0, ds.y);
    vec2 lap = texture(prevTex, src + dx).rg + texture(prevTex, src - dx).rg
             + texture(prevTex, src + dy).rg + texture(prevTex, src - dy).rg - 4.0 * last.rg;

    float pores = culturePores((local + eddy * .042) * (3.17 + .93 * score.w), zoom, t);
    vec3 cells = cultureCells(local);
    vec4 nerve = culturePulse(local, pores, cells);
    float activity = nerve.x * (0.46 * melody.y + melody.w) + nerve.z;
    // Let each pore respond to its own frequency. Small treble attacks
    // feed the fastest-growing parts first.
    vec3 band = voice(0.22 * uv.x + 0.78 * pores);
    float seed = smoothstep(0.38, 0.61, pores + 0.065 * thump() + 0.042 * band.z);
    seed = mix(seed, 1., nerve.y * smoothstep(.02, 1.4, activity));
    float colony = max(nerve.w, cells.z * nerve.x);
    seed = mix(seed, 1., colony);
    vec2 fresh = vec2(0.97 - 0.7 * seed, 0.01 + 0.41 * seed);
    if (last.r + last.g < 0.01) return vec3(fresh, pores);

    // Let the outer wall go dormant while the lead keeps the nucleus
    // alive. The bass return restarts growth along the branching veins.
    float nucleus = nerve.x * (.38 * melody.y + .52 * melody.w);
    float stepTime = dt * mix(.036 + nucleus, 1., support);
    // Keep the explicit diffusion step within its stability limit.
    float feed = 0.030 + 0.010 * score.x + 0.007 * note();
    float loss = 0.061 - 0.005 * song.z;
    float growth = last.r * last.g * last.g;
    vec2 react = vec2(feed * (1.0 - last.r) - growth, growth - (feed + loss) * last.g);
    vec2 state = last.rg + min(1.25, 60.0 * stepTime) * (react + vec2(0.17, 0.082) * lap);
    float supply = (0.48 + 0.42 * band.x + 1.6 * band.z + 2.8 * snapLight() + 1.9 * surge) * seed * stepTime;
    supply += 3.2 * stepTime * nerve.y * min(1.5, activity);
    state = mix(state, vec2(0.39, 0.36), supply);
    state = mix(state, vec2(.23, .53), 1. - exp(-13. * stepTime * colony));
    state = mix(fresh, state, keep);
    return vec3(clamp(state, 0.0, 1.0), pores);
}

float cultureGrowth(vec3 state) { return dot(state, vec3(-0.22, 2.45, 0.53)); }

float cultureRelief(float h) {
    return 0.56 * smoothstep(0.12, 1.29, h) + 0.31 * bell(h - 0.64, 0.17)
         + 0.13 * bell(h - 1.14, 0.23);
}
float cultureHeight(vec2 uv) {
    return cultureRelief(cultureGrowth(textureLod(prevTex, fbUV(uv), 0.0).rgb));
}

// Translucent inclusions in the tissue. Their centres shift under the
// membrane, and their radii follow the local band. Return coverage,
// a bright crescent on the light side, and a shaded opposite edge.
vec3 cultureVesicles(vec2 q, float pulse, vec2 key) {
    vec2 cell = floor(q);
    float h = hash12(cell);
    float radius = .112 + .24 * hash12(1.7 * cell + 2.) + .085 * pulse;
    vec2 p = fract(q) - 0.5 + (0.94 - 2.16 * radius) * (vec2(h, hash12(cell + 17.0)) - 0.5);
    p /= radius;
    float r = length(p);
    float s = dot(p, key);
    float cover = 1.0 - smoothstep(0.83, 1.09, r);
    float edge = bell(r - 0.84, 0.18);
    float glint = bell(length(p - key * .52), .18) + .27 * bell(length(p + key * .66), .32);
    float cluster = smoothstep(0.19, 0.57, vnoise(cell * 0.33) - 0.32 * h);
    return cluster * vec3(cover, edge * max(s, 0.0) + glint, edge * max(-s, 0.0));
}

vec3 cultureSharp(vec2 uv, vec3 base) {
    float growth = cultureGrowth(base);
    float support = backingMotion();
    vec4 motion = backingDrift();
    float pos = backingTravel().x;
    vec2 local = plane(uv) - cultureAxis(pos);
    vec3 cells = cultureCells(local);
    vec4 nerve = culturePulse(local, base.b, cells);
    // The walls contract on the beat, then relax around the newly
    // seeded tissue. The build pulls them tight until the bass returns.
    float lock = cue.z * music() * smoothstep(.08, .53, travel.z) * support;
    float stretch = -cos(2. * PI * tm.z) * lock;
    float radius = .232 + .102 * support + .117 * motif.w + .045 * travel.w;
    radius = mix(radius, .146 + .035 * aim.w, cells.z);
    radius += (.067 - .032 * cells.z) * stretch + .146 * arrange.y - .116 * arrange.w;
    radius += .061 * (players.z + spot.x) + .037 * (backingParts.x + voicing.w);
    radius += .029 * (players.y + lowPart()) + .023 * drumPart();
    float rim = length(cells.xy * vec2(.79, 1.14)) - radius;
    rim += .15 * (.51 - base.b) + .084 * (.56 - growth) - .064 * nerve.x;
    // The impact reaches the membrane at different times along each
    // branch. Push the wall out where the pulse actually catches it.
    rim -= .053 * nerve.z * (.34 + .66 * nerve.y);
    float colony = 1. - smoothstep(-.067, .055, rim);
    float shell = fineLine(rim, .007 + .009 * nerve.y, .71 * fwidth(rim));
    vec3 band = voice(0.22 * uv.x + 0.78 * base.b);
    float pulse = (.48 * band.x + .36 * band.z + .16 * thump()) * (.17 + .83 * support);
    float membrane = growth - 0.57 - 0.083 * flex.x - 0.062 * pulse;
    float aa = max(fwidth(membrane), 0.002);
    float lip = fineLine(membrane, 0.039, aa) * (0.039 / (0.039 + aa));
    float vein = fineLine(membrane + 0.16, 0.022, aa) * (0.022 / (0.022 + aa));
    // A convex lip rises above each reaction front. Its shadow moves
    // through the fluid below, attenuated by the membrane's thickness.
    vec2 toUV = vec2(1.0 / aspect(), 1.0);
    vec2 d = toUV * max(0.0037, 1.0 / res.w);
    vec2 dx = vec2(d.x, 0.0), dy = vec2(0.0, d.y);
    vec2 grad = vec2(cultureHeight(uv - dx) - cultureHeight(uv + dx),
                     cultureHeight(uv - dy) - cultureHeight(uv + dy));
    vec3 n = normalize(vec3(grad * (.039 + .022 * pulse) + 3.6 * d.y * local, 2.0 * d.y));
    vec2 key = spin2(0.39 * motion.y + fx.z * 6.28 + .66 * motif.z) * vec2(0.8, 0.6);
    float h = cultureRelief(growth);
    float shadow = max(cultureHeight(uv + key * toUV * 0.023) - h,
                       cultureHeight(uv + key * toUV * 0.059) - h - 0.14);
    float light = 0.13 + 0.87 * max(dot(n, vec3(key * 0.87, 0.49)), 0.0);
    light *= 1.0 - 0.87 * smoothstep(0.021, 0.38, shadow);
    float gloss = pow(max(0.0, dot(n, vec3(key * 0.74, 0.67))), 14.0);
    float hue = .086 + .17 * base.b + .21 * motif.x;
    vec3 tissue = dye(hue);
    vec3 luminous = dye(hue + .32 + .07 * flex.y);
    vec3 pearl = glintColour(luminous);
    // Fine, concentric filaments follow the reaction front. Suppress
    // unresolved bands on the steep side of a cell.
    float fibre = 3.6 * growth + .74 * base.b - .22 * motion.z;
    float spacing = fwidth(fibre);
    float lines = fineLine(fract(fibre) - 0.5, 0.074, spacing) * (1.0 - smoothstep(0.08, 0.51, spacing));
    // The luminous inclusions sit at two depths under the moving lens.
    // Each group grows to become the foreground before it defocuses.
    float zoom = 0.52 * pos + 0.11 * travel.w;
    vec2 inner = local - n.xy * (.013 + .015 * nerve.x);
    inner += 0.038 * vec2(base.b, base.g) + 0.013 * sin(13.0 * inner.yx + 0.43 * motion.x);
    vec3 bubbles = vec3(0.0);
    for (int i = 0; i < 2; ++i) {
        float section = floor(zoom) + float(i);
        float distanceZ = float(i) - fract(zoom);
        mat2 angle = spin2(0.53 + 1.23 * section);
        vec2 micro = angle * inner * (8.5 * exp2(2.5 * distanceZ)) + 7.3 * section;
        micro += 0.11 * motion.w;
        float focus = 1.0 - smoothstep(0.11, 0.97, abs(distanceZ));
        bubbles += cultureVesicles(micro, pulse, angle * key) * focus;
    }
    float skin = smoothstep(0.48, 0.99, growth);
    float crest = sin(17.0 * base.b + 5.2 * growth - 2.6 * motion.x);
    float spark = pow(max(0.0, crest), 6.0) * (0.16 + 0.82 * band.z + 0.36 * pulse);
    vec3 c = tissue * (0.033 + 0.27 * base.g + 0.26 * bell(membrane - 0.29, 0.19));
    c *= 1.0 - skin * (0.29 * bubbles.x + 0.44 * bubbles.z);
    c += luminous * (.13 + .29 * note() + .27 * spark) * bell(membrane, .24);
    c += (luminous + .23 * tissue) * (.29 * vein + lines * (.075 + .24 * strike() + .34 * spark));
    // The finer capillaries run in groups through the high tissue.
    // Their leading edge is a delayed trace of this region's spectrum.
    float vessels = 4.7 * base.b + 0.67 * growth + 0.23 * sin(37.0 * inner.y + motion.w);
    float aaV = fwidth(vessels);
    float threads = fineLine(fract(vessels) - 0.5, 0.034, aaV) * (0.034 / (0.034 + aaV));
    float flow = spectrumAt(0.22 * uv.x + 0.78 * base.b, 0.68 * smoothstep(0.0, 0.78, membrane));
    c += tissue * threads * skin * (0.18 + 0.86 * flow + 0.53 * band.z);
    c *= 0.17 + 1.24 * light;
    c += pearl * ((0.48 + 0.65 * snapLight() + 0.63 * pulse) * lip + 1.31 * gloss);
    float glow = nerve.x * (.38 + melody.y + 1.2 * melody.w + .67 * cells.z) + .91 * nerve.z + 1.37 * nerve.w;
    c += (luminous + pearl) * bubbles.y * (.31 + .76 * skin) * (.38 + .5 * pulse + .43 * timbre.z + .36 * glow);
    // The nucleus backlights the gaps and the thinner walls. Keep dark
    // pockets on the lee side so the pulse passes under the outer skin.
    c *= .58 + .36 * arrange.x + .45 * nerve.x;
    float through = (1. - .82 * skin) * (1. - .66 * smoothstep(.06, .37, shadow));
    vec3 plasma = mix(showTint(accCol.rgb) * music(), pearl, .34);
    c += plasma * glow * through * (.18 + .73 * nerve.y + .37 * vein);
    c += (pearl + luminous) * (lines + .71 * lip) * (.13 + .73 * nerve.y)
       * (glow + arrange.z * nerve.x);
    // The backlit wall is sharp on the lit side. Scattered light from
    // its edge carries into the dim tissue outside the focal plane.
    float scatter = bell(rim, .074);
    float edgeLight = smoothstep(-.21, .22, dot(local, key));
    // A fine reflection just inside the translucent cell wall. Soften it
    // into the existing rim as the wall turns away from the light.
    float glint = bell(rim + .003, .0013 + .82 * fwidth(rim));
    shell += detailScale() * edgeLight * (.52 * glint - .09 * shell);
    c *= .059 + .087 * motif.w + .91 * colony + .18 * nerve.z;
    c += (luminous + plasma) * scatter * (.051 + .14 * edgeLight + .16 * pulse);
    c += pearl * shell * (.15 + edgeLight * (.62 + .51 * timbre.w + .47 * band.z));
    c += plasma * bubbles.y * colony * (.24 + .86 * melody.y + .53 * timbre.z);
    float dark = smoothstep(.10, .48, abs(membrane));
    return c * (1. - .51 * dark) * (.62 + .28 * level() + .32 * thump() + .16 * cue.x);
}
