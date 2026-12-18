// Mercury. The feedback buffer carries surface height, film thickness
// and a travelling stain. Lighting comes last, so reflections stay sharp
// as older folds are dragged under the new oil.
// The camera banks along a winding flight path. Each ray hits the surface
// at Z = height / (horizon - screen Y), so the nearby oil flows past
// much faster than the folds on the horizon.
vec2 mercuryEye(float z) {
    return vec2(0.18 * sin(0.86 * z + fx.z * 6.28), 0.76 * z);
}
vec2 mercuryLens() {
    return vec2(.48 - .1 * travel.z - .093 * travel.w,
                .32 - .11 * motif.w + .067 * travel.w + .081 * arrange.w);
}
mat2 mercuryBank(float z) {
    return spin2(.038 * sin(.74 * z + fx.z * 6.28) + .064 * motif.z);
}

// A travelling pressure point draws a winding wake from the horizon
// towards the eye. Directly below it the oil has the current pitch and
// nearer folds retain the shape of the preceding notes.
vec2 mercuryTrail(float x, float z) {
    float behind = 1.06 + .21 * arrange.w - .13 * arrange.y - z;
    float lead = leadAt(2.23 * max(0., behind));
    float bend = .17 * sin(3.43 * z + 6.28 * motif.x)
               + .085 * sin(.56 * drift.y - 5.2 * z);
    // A picked string cuts ripples across the wake, a sustained
    // section widens the bend. The lead draws a deeper central channel.
    vec4 part = playing();
    bend += .054 * part.x * sin(15. * z - drift.y) + .086 * part.z * cos(4. * z);
    bend += .14 * soloLift() + .086 * rootTurn();
    behind += .072 * part.y - .061 * part.w + .053 * backingParts.x;
    return vec2(x - bend - .34 * lead, behind);
}

// A high, thin passage can keep the level up after the bass disappears.
// Let the short bass envelope and the longer arrangement agree before
// stirring up the whole sheet. A returning bass can open it immediately.
float mercuryBody() {
    float low = smoothstep(.08, .39, timbre.x);
    float backing = smoothstep(.28, .90, arrange.x);
    return mix(1., max(arrange.y, backing * (.17 + .83 * low)), music());
}

// The reflection draws taut once per beat. Let a real drum bend it
// independently, even on an offbeat or before tempo lock.
float mercuryImpact(float body) {
    // Let the hit start the motion, then follow through on the count.
    float pulse = cue.z * bell(fract(tm.z + .405) - .5, .108);
    float drum = max(kickEnv() * (.25 + .75 * smoothstep(.18, .63, kickBass.x)), .78 * snareEnv());
    return music() * (.06 + .94 * body) * min(1.3, .71 * pulse + .95 * drum);
}

// Each of the last four kicks lifts its own ridge at the far shore.
// A crest takes three beats to reach the camera. Leave a gap for a rest.
vec2 mercuryWaves(vec2 ray, float horizon, float fold) {
    float rate = mix(2., clamp(tm.w / 60., .8, 3.6), cue.z);
    vec4 age = min(kicks * rate, vec4(4.));
    float x = ray.x - .14 * motif.z;
    float distanceDown = (horizon - ray.y - .109) / (horizon + .39);
    // Curved fronts accelerate into the foreground. Short waves on
    // the oil bend each reflection without breaking up the silhouette.
    float path = distanceDown + .19 * x * x + (.006 + .012 * distanceDown) * fold;
    vec4 gap = (path - age * (.15 + .061 * age)) / (.014 + .008 * age);
    vec4 weight = .07 + .93 * smoothstep(.30, .75, kickBass);
    vec4 gain = weight * (1. - smoothstep(2.65, 3.46, age)) * music() * keyCol.a;
    vec4 lee = gap + 1.86;
    return min(vec2(1.), vec2(dot(gain, exp(-gap * gap)), dot(gain, exp(-.52 * lee * lee))));
}

// Preserve smaller folds where the projected sheet fills enough texels.
// The distant oil and small preview buffers keep the broad filter.
float mercuryDetail(float belowHorizon) {
    return smoothstep(.11, .49, belowHorizon) * smoothstep(480., 1080., res.w);
}

vec3 mercuryLight(vec2 uv, out float relief) {
    relief = .5;
    vec2 lens = mercuryLens();
    vec2 ray = mercuryBank(travel.x) * plane(uv);
    if (ray.y > lens.y - .043) return vec3(.5, .5, 0.);
    float z = lens.x / (lens.y - ray.y);
    float body = mercuryBody();
    float impact = mercuryImpact(body);
    vec2 p = z * vec2(ray.x, 1.0) + mercuryEye(travel.x);
    float t = drift.w * 0.39 + 6.28 * fx.z;
    vec2 current = vec2(sin(p.y * 5.2 + t) + 0.37 * fx2.x,
                        cos(p.x * 4.3 - 0.8 * t) + 0.37 * fx2.y);
    current += 0.4 * vec2(sin(p.x * 7.3 + drift.y), cos(p.y * 8.6 - drift.z));
    vec2 offset = z * vec2(ray.x, 1.0) - vec2(0.0, 0.95);
    current += offset * (1.2 * cue.x - 0.52 * song.z);
    vec2 trail = mercuryTrail(ray.x, z);
    float pressure = bell(length(trail * vec2(1., .77)), .29);
    current += vec2(trail.x, -trail.y) * pressure * (3.2 * melody.y + 6.7 * melody.w);
    // Reproject the displaced fluid parcel into the previous view.
    // A retreat reveals new oil at the foot of the picture.
    float dt = min(tm.y, 0.05);
    float prevZ = travel.x - dt * travel.y;
    vec2 prev = p - mercuryEye(prevZ) - dt * current * (0.078 + 0.14 * thump()) * (.17 + .83 * body);
    vec2 screen = vec2(prev.x, -lens.x) / max(0.09, prev.y) + vec2(0.0, lens.y);
    vec2 back = 0.5 + transpose(mercuryBank(prevZ)) * screen / vec2(aspect(), 1.0);
    float kept = fluidHistory(uv, back);
    // Surface tension diffuses the advected height before it is written
    // back to the half precision target. Otherwise tiny rounding errors
    // build into speckled specular highlights after a few beats.
    vec2 sampleAt = fbUV(clamp(back, 0.001, 0.999));
    float diffusion = mix(.0017, .00132, mercuryDetail(lens.y - ray.y));
    vec2 spread = sqrt(60.0 * dt) * diffusion * vec2(1.0 / aspect(), 1.0);
    vec3 last = textureLod(prevTex, sampleAt + spread, 0.0).rgb
              + textureLod(prevTex, sampleAt - spread, 0.0).rgb;
    spread.y = -spread.y;
    last += textureLod(prevTex, sampleAt + spread, 0.0).rgb
          + textureLod(prevTex, sampleAt - spread, 0.0).rgb;
    last *= 0.25;

    // Keep the large folds anchored in world coordinates. Rotating
    // around a distant origin would accelerate as the song went on.
    vec2 q = spin2(fx.z * 6.28) * p * 2.67;
    q += sin(q.yx * 0.77 + drift.x * 0.36) * (0.37 + 0.51 * flex.w);
    q += .33 * current + .087 * sin(2.4 * q.yx - t);
    // Rotate each octave into the last to avoid a fixed wave direction.
    vec2 phase = vec2(0.56 * drift.x, -0.44 * drift.y);
    for (int i = 0; i < 4; ++i) {
        q = spin2(1.13) * q;
        float k = float(i) + 1.0;
        q += sin(k * q.yx + phase) * (0.75 + 0.09 * note()) / k;
        phase = phase.yx + vec2(2.9, 0.47 * k);
    }
    float bass = sin(q.x + 0.63 * cos(q.y + t) - 0.58 * drift.x);
    float mid = cos(1.22 * q.y + 0.68 * sin(q.x * 1.7 - t) + phase.y);
    float film = 0.5 + 0.23 * mid + 0.19 * cos(q.x + q.y - 0.47 * drift.z);
    // Let the surface settle to a mirror in a break, keeping the lead
    // note's wake. A crest and its trailing trough displace the oil.
    float chop = .036 + body * (.41 + .31 * level()) + .24 * impact;
    vec2 waves = mercuryWaves(ray, lens.y, mid);
    // The alpha channel carries both faces of the wave through the
    // same parallax as the film, including on an unsigned RGBA8 target.
    relief = .5 + .5 * (waves.x - waves.y);
    float ridge = 0.52 * film + 0.48 * uv.x;
    vec3 band = voice(ridge);
    float h = 0.25 * bass + 0.13 * mid;
    h += (0.014 * band.x + 0.023 * band.z) * cos(13.0 * film + 0.83 * drift.z);
    h += (0.028 + 0.023 * snapLight()) * sin(4.0 * q.x + 2.3 * q.y + drift.z);
    h = .5 + chop * h + (.12 + .06 * aim.w) * (waves.x - .68 * waves.y);
    // The displaced film piles up at each side of the wake. A bass
    // re-entry pushes the two banks apart through the advancing oil.
    float bank = sqrt(trail.x * trail.x + .0036) - .39 * trail.y + .039 * mid;
    float lift = bell(bank - .095, .09) - .51 * bell(bank + .033, .082);
    float rolling = bell(bank - .72 * (1. - arrange.y), .13) * arrange.y;
    h += (.091 * lift - .069 * pressure) * (.71 * melody.y + melody.w) * (.42 + .58 * body);
    h += .096 * rolling + .019 * bell(bank - .14, .16) * sin(54. * bank - 2.4 * drift.y) * timbre.y;
    film += .077 * lift * (melody.y + .46 * arrange.z);
    float wet = bell(film - 0.57 - 0.08 * note(), 0.05) * (0.32 + 0.68 * strike());
    kept *= smoothstep(0.0, 0.08, last.x);
    float memory = kept * exp(-dt * (2.1 + 2.7 * body + 8. * impact + 2.1 * flex.y + 31. * (waves.x + waves.y)));
    vec2 surface = clamp(vec2(h, film), 0.0, 1.0);
    return vec3(mix(surface, last.xy, memory), max(wet, last.z * kept * exp(-dt * 1.93)));
}

float mercuryDepth(vec2 uv) { return surfaceSample(uv).r; }

// Average opposite slopes on a ring. A single texel's difference can
// turn the half precision height steps into glitter on a shallow fold.
vec2 mercurySlope(vec2 uv, vec2 toUV, float detail) {
    float w = max(mix(.0068, .0042, detail), 1.25 / res.w);
    vec2 d = toUV * w;
    vec2 axes = vec2(mercuryDepth(uv + vec2(d.x, 0.0)) - mercuryDepth(uv - vec2(d.x, 0.0)),
                     mercuryDepth(uv + vec2(0.0, d.y)) - mercuryDepth(uv - vec2(0.0, d.y)));
    d *= 0.707107;
    float major = mercuryDepth(uv + d) - mercuryDepth(uv - d);
    d.y *= -1.0;
    float minor = mercuryDepth(uv + d) - mercuryDepth(uv - d);
    return (axes + 0.707107 * vec2(major + minor, major - minor)) / (4.0 * w);
}

// A narrower reflected source keeps its energy across a curved fold.
// bell has variance w^2/2. A pixel adds (dx^2 + dy^2)/12 in source space.
float mercuryGlint(float d, float width) {
    vec2 delta = vec2(dFdx(d), dFdy(d));
    float core = .86 * width;
    float filtered = sqrt(core * core + dot(delta, delta) / 6.);
    return bell(d, filtered) * (width / filtered);
}

vec3 mercurySharp(vec2 uv, vec3 base) {
    // The projected height map displaces the ray along the viewing
    // direction. The ridges slide in front of the valleys as we descend.
    vec2 toUV = vec2(1.0 / aspect(), 1.0);
    vec2 lens = mercuryLens();
    float body = mercuryBody();
    float impact = mercuryImpact(body);
    vec2 ray = mercuryBank(travel.x) * plane(uv);
    float altitude = ray.y - lens.y;
    float z = lens.x / max(.043, -altitude);
    vec2 trail = mercuryTrail(ray.x, z);
    vec2 eye = vec2(0.12 * sin(0.52 * drift.x) + 0.06 * fx.x, 0.34 + 0.29 * travel.z);
    vec2 point = uv + (0.052 + 0.038 * travel.z) * (base.r - 0.5) * eye * toUV / z;
    // Pitch the near sheet towards the viewer on the attack. Keep
    // the horizon fixed so the motion reads against the distant shore.
    float reach = smoothstep(.08, .68, -altitude);
    point.y += .051 * impact * reach;
    // Keep the parallax ray on the sheet too. A clamped normal at the
    // bottom of a deep valley otherwise reflects a horizontal stripe.
    fluidHistory(uv, point);
    vec4 surface = textureLod(prevTex, fbUV(point), 0.0);
    base = surface.rgb;
    vec2 grad = mercurySlope(point, toUV, mercuryDetail(-altitude));
    vec3 n = normalize(vec3(grad * (.16 + .10 * body + .15 * flex.x + .14 * impact) / max(.58, z), 1.));
    vec3 r = reflect(normalize(vec3(plane(uv) * 0.33 + eye, -1.0)), n);
    // The sky and its reflection share a moving source. It follows
    // the lead while the path below carries the notes already played.
    float bearing = .24 * sin(.33 * drift.y + 6.28 * motif.x) + .36 * leadAt(0.);
    vec2 key = normalize(vec2(bearing - ray.x * .34, 1.));
    vec2 along = vec2(-key.y, key.x);
    float slit = dot(r.xy, key) + 0.27 * r.z;
    float edge = r.z + 0.25 * r.y + sin(drift.y * 0.69) * 0.19;
    float phase = .21 * base.g + .19 * motif.x + .074 * base.b;
    float arc = 3.2 * base.g + 2.6 * base.r + .36 * edge - drift.z * .21;
    float aa = fwidth(arc);
    float fine = bell(fract(arc) - 0.5, 0.037 + aa) * (0.037 / (0.037 + aa));
    vec3 oil = dye(phase);
    vec3 foil = dye(.56 + .21 * motif.x + .052 * edge);
    vec3 gloss = glintColour(foil);
    // Two samples along a grazing key light darken the lee of a ridge.
    // The white glint and the coloured line move in opposite directions.
    float ridge = base.r - mercuryDepth(point + toUV * key * 0.029);
    float horizon = base.r - mercuryDepth(point + toUV * key * 0.083);
    float shadow = smoothstep(0.025, 0.25, max(ridge, horizon * 0.64));
    float facing = smoothstep(-0.45, 0.87, dot(key, n.xy) + 0.34 * n.z);
    float light = (0.28 + 0.72 * facing) * (1.0 - 0.78 * shadow);
    float path = dot(r.xy, along);
    float u = 0.5 + 0.48 * path;
    vec3 band = voice(u);
    vec3 lampColor = lamp(led(u), oil);
    float scan = path - .42 * bearing;
    float beam = slit - 0.39 - 0.20 * cos(1.07 * drift.x) + 0.09 * band.x + .28 * impact;
    float hot = bell(scan, 0.21 + 0.25 * band.y);
    float flare = mercuryGlint(beam, 0.049 + 0.041 * hot) * (0.24 + 1.6 * hot + 0.52 * band.z);
    float rim = mercuryGlint(edge, 0.045) * (0.34 + 0.81 * bell(2.0 * path - scan, 0.41));
    // The softbox has a segmented colour reflection behind the white
    // leading edge. Let each frequency flex one segment of the image.
    float slats = 23.0 * u + 0.5;
    beam += .12 * voicing.z + .09 * voicing.w;
    float spread = fwidth(slats);
    float slitLight = bell(fract(slats) - 0.5, 0.19 + spread)
                    * (1.0 - smoothstep(0.13, 0.63, spread));
    float reflected = bell(beam + 0.18 + 0.06 * band.y, 0.043 + 0.11 * band.x);
    // A black chrome reflection interrupts the bands of interference.
    float valley = smoothstep(0.02, 0.88, abs(slit + 0.12));
    vec3 c = oil * (.016 + valley * (.17 + .24 * base.b + .21 * level())) * light;
    c += foil * (.053 + .25 * note()) * bell(slit + .62, .23) * (1. - .82 * facing);
    c += (foil + lampColor) * (.16 + .34 * band.x + .37 * snapLight()) * bell(edge, .135);
    c += gloss * (.63 + .39 * strike()) * (flare * light + .57 * rim);
    c += (lampColor + oil) * reflected * slitLight * (0.14 + 0.83 * band.x + 0.92 * band.z) * light;
    c += (gloss + foil) * fine * (.046 + .12 * score.x + .22 * snapLight()) * (.24 + light);
    // The sky reflects most brightly along the undulating channel
    // cut through the metal by the current phrase.
    float river = bell(trail.x + .16 * n.x, .19 + .18 * motif.w);
    float centre = bell(trail.y, .62);
    c *= .45 + .43 * arrange.x + .36 * river * centre;
    float glint = .62 * r.x + .17 * r.z + .38 * ray.x - .63 * bearing;
    float sheen = mercuryGlint(glint, .062 + .052 * melody.w);
    float source = .33 + .59 * melody.y + 1.36 * melody.w + .62 * timbre.w;
    source += .73 * spot.x + .31 * chordTone(slats) + .47 * drumPart() + .36 * lowPart();
    float echo = motif.y * bell(glint + .31 + .19 * r.y, .072);
    float axis = ray.x - bearing;
    float beamPath = bell(axis + .24 * n.x, .21 + .11 * centre);
    c += (sheen * gloss + (.27 * echo + .19 * bell(glint, .26)) * foil)
       * source * (.64 * river + beamPath) * (.36 + centre) * (.16 + 1.6 * light);
    c *= (.51 + .49 * valley) * (.24 + .36 * body + .21 * level() + .37 * impact + .21 * cue.x);

    // Swing the sun's reflection from one bank to the other, turning
    // on the beat even when a kick is missing. In a break it narrows
    // back to the original path. Only actual kicks raise new crests.
    float swing = cos(PI * (mod(beat.x, 2.) + tm.z));
    float roll = .14 * sin(PI * rhythm.x) + (.36 + .19 * aim.w) * swing;
    float focus = axis + reach * (bearing - roll) + .13 * n.x;
    float sweep = cue.z * music() * body * bell(focus, .044 + .083 * reach + .07 * impact);
    c += sweep * reach * (foil + .44 * gloss) * (.15 + .85 * light + .88 * impact) * (.32 + .68 * facing);
    // The snare sends two glints out along the existing ridges.
    float split = abs(axis) - 2.19 * ages2.x / tscale();
    float glints = bell(split, .093) * (1. - smoothstep(.3, .64, ages2.x / tscale()));
    float waveFace = 2. * surface.a - 1.;
    c *= 1. + .73 * min(0., waveFace);
    float crest = max(0., waveFace);
    float shine = .42 + .48 * facing + .92 * sweep + 1.67 * glints + .24 * aim.w + .72 * impact;
    c += crest * (.24 * foil + gloss * crest * shine);
    // A stroke at the far shore spreads into the metal on the attack.
    // Its reflected stripes break on the normals of the older waves.
    float fan = bell(axis + .22 * n.x, .14 + reach * (.16 + .52 * impact));
    c += (foil * .34 + gloss * light) * fan * impact * (.31 + .74 * facing + glints);
    // Constrict the reflection before a peak. When the bass returns,
    // the edges of that channel peel away towards the sides of the lake.
    float channel = abs(axis + .068 * n.x) - .56 * max(.0, -altitude - .1);
    float close = smoothstep(.18, .98, arrange.w) * (1. - arrange.y);
    c *= 1. - .82 * close * smoothstep(-.07, .19, channel);
    float bank = bell(channel - .89 * (1. - arrange.y), .051 + .033 * centre);
    c += (foil + gloss * (.4 + light)) * bank * 1.73 * arrange.y;

    // At great distance the ridges disappear in a thin layer of
    // illuminated vapour. A gust reveals more sky on the bass return.
    float cloud = vnoise(vec2(.41 * drift.w + 3.2 * ray.x, 12. * altitude));
    float height = altitude + .061 + .009 * (cloud - .5);
    float haze = bell(height, .081 + .085 * motif.w);
    vec3 sky = dye(.16 + .15 * motif.x) * (.009 + haze * (.039 + .064 * cloud));
    float spreadSky = bell(axis, .32 + .22 * motif.w);
    float opening = .28 + .36 * level() + .23 * body + .56 * impact + .46 * arrange.y + .32 * melody.w;
    sky += foil * haze * spreadSky * opening * (.16 + .38 * cloud);
    sky += gloss * opening * (bell(height, .009) * (.17 + spreadSky)
         + .86 * bell(axis, .093) * bell(height, .057));
    // Let the liquid cut into the distant light. A vertical ribbon
    // of small reflections keeps it anchored to the moving surface.
    float limb = length(vec2(axis, height - .009)) - (.032 + .015 * motif.w);
    sky += (gloss + .21 * foil) * opening * (1. - smoothstep(-.002, .004, limb))
         * smoothstep(-.012, .004, height);
    c += gloss * opening * bell(axis + .13 * n.x, .047 + .056 * centre)
       * smoothstep(.22, .89, n.z) * (.13 + .91 * light);
    // When the backing falls away, leave the moving lead reflected
    // on still oil. The first low note brings back the broken facets.
    vec3 mirror = oil * (.021 + .029 * river)
                + foil * bell(axis + .09 * n.x, .063 + .11 * reach) * (.07 + .24 * melody.y);
    c = mix(mirror, c, .18 + .82 * smoothstep(.14, .77, body));
    float mist = smoothstep(-.19, -.059, altitude);
    return mix(c, sky, mist);
}
