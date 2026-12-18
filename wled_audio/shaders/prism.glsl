// Kaleido. Interpolate two periodic mirror systems instead of changing
// the number of sectors in steps. Each fold inherits the warped seams
// of the previous one, like differently coloured layers of blown glass.
vec2 kaleidoEye() {
    float follow = .46 + .54 * backingMotion();
    return vec2(.083 * cos(backingTravel().x * .69), follow * (.047 * travel.w + .091 * leadAt(.0)));
}

float kaleidoTurn() { return smoothstep(.55, 1., tm.z); }

vec2 kaleidoGlass(vec2 p, float aperture, float gather) {
    vec4 flow = backingDrift();
    float backing = backingMotion();
    float spin = .094 * flow.x + fx.z * 6.28 + .39 * motif.z;
    float r = length(p);
    float a = atan(p.y, p.x + 0.000001) + spin;
    float radius = r * (2.42 + .66 * flex.w - .23 * flex.x * backing - .16 * cue.x);
    // Swing the inner glass to the next stop just before each beat.
    // Alternating stops meet at the phase wrap, even as beat lock fades.
    float stop = (mod(beat.x, 2.) - .5) * (1. - 2. * kaleidoTurn());
    float inner = 1. - smoothstep(.19, .56, radius - aperture);
    float rock = .43 * stop * cue.z * music() * backing;
    // The outer facets recoil on real snares, including off-grid fills.
    // Keep the previous stroke during a roll while the new one starts.
    vec2 age = snares.xy / tscale();
    vec2 recoil = smoothstep(.0, .068, age) * (1. - smoothstep(.068, .36, age));
    float answer = -.19 * max(recoil.x, recoil.y) * music() * backing;
    // Straighten the twisted seams into continuous spokes in a build.
    float twist = .092 * sin(3.5 * r - .34 * flow.y);
    // A kick winds just the hinge between the inner and outer panes.
    // A lone lead can keep tilting the panes while the hinges lock.
    twist += .13 * kickEnv() * backing * music() * (4. * inner * (1. - inner));
    a += (1. - gather) * motionRate() * (twist + mix(answer, rock, inner));
    // Keep a recognisable mirror arrangement for each phrase. A reprise
    // opens a second tier of smaller reflections in the same orientation.
    float facets = smoothstep(.14, .91, motif.x + .21 * motif.y + .17 * sin(.35 * flow.y));
    // Bend alternate mirror tiers. Crossfade symmetry instead of
    // switching facet counts abruptly on a change of harmony.
    vec4 part = playing();
    facets = mix(facets, .5 + .42 * voicing.z, .43 * abs(voicing.z));
    a += .18 * rootTurn() + .17 * (part.x - part.y) * (2.*inner-1.);
    a += .26 * soloLift() * inner + .094 * backingParts.x;
    radius *= 1. + .11 * part.w - .09 * part.z - .16 * spot.x;
    float b = mix(cos(4.0 * a), cos(7.0 * a), facets);
    float wedge = acos(clamp(b, -1.0, 1.0)) * mix(0.25, 0.143, facets);
    vec2 q = radius * vec2(cos(wedge), sin(wedge));
    return q + .027 * sin(5.3 * q.yx + flow.yx);
}

// Fly through a succession of staggered sheets. Each is tied to a
// world depth, so reversing reveals the same folds in reverse order.
// XY stores the point on the warped glass. Z is the signed distance
// from its opening, and W is its coverage in front of the next sheet.
vec4 kaleidoLayer(vec2 p, float layer, float distanceZ) {
    float angle = layer * 1.813 + 6.28 * fx.z;
    // The iris closes as the facets line up. A drop throws it past
    // its normal opening, then it settles over the next two beats.
    // Settle all the layers on a common centre in the break. Reopen
    // slightly off-axis so each ring has its own moving reflection.
    float gather = max(smoothstep(.21, .94, arrange.w), .78 * (1. - backingMotion()));
    vec2 centre = .07 * (1. - gather) * vec2(sin(angle), cos(1.34 * angle));
    vec2 local = (p - kaleidoEye()) * distanceZ * .86 - centre;
    float age = ages.z / tscale();
    float release = smoothstep(.0, .075, age) * (1. - smoothstep(.075, .98, age));
    float aperture = .43 + .19 * motif.w + .09 * travel.z - .16 * gather;
    aperture += .047 * lowPart() + .038 * drumPart();
    aperture += .14 * arrange.y + .32 * release * music();
    vec2 q = kaleidoGlass(spin2(angle) * local, aperture, gather);
    float scallop = .09 * sin(q.y * 8.0 + angle) + .065 * cos(q.x * 6.5 + backingDrift().y);
    // An interval travels from the nearest bevel to the deepest pane.
    float pitch = leadAt(.46 * distanceZ);
    // Catch the live edge immediately, with the pane itself turning
    // through the interval. Keep the fine facets stable on short trills.
    float turn = (.31 * pitch + .23 * leadAt(.46 * distanceZ + .14)) * (1. - .72 * gather);
    q = spin2(turn) * q;
    float opening = length(q) + scallop - aperture;
    float nearEdge = smoothstep(-0.035, 0.035, opening);
    float farSheet = smoothstep(1.14, 2.0, distanceZ);
    float cover = mix(nearEdge, 1.0, farSheet);
    cover *= smoothstep(0.08, 0.44, distanceZ) * (1.0 - smoothstep(2.46, 3.0, distanceZ));
    return vec4(q, opening, cover);
}

vec3 kaleidoPane(vec2 q, float layer) {
    vec4 flow = backingDrift();
    float t = flow.w * .34 + 1.736 * layer;
    vec2 facet = q;
    float thickness = 0.57 * q.x + 0.33 * q.y;
    float joint = 1.0;
    float flare = 0.0;
    // Curved folds at progressively finer scales. Bass turns the first
    // pair of mirrors. Treble brings out the small seams at the end.
    for (int i = 0; i < 3; ++i) {
        float k = float(i);
        float tilt = 0.78 + 0.36 * sin(t + 1.76 * k + motif.x) + 0.068 * flex.y;
        vec2 shift = vec2(0.51 + 0.19 * cos(flow.x * 0.72 + k), 0.23 + 0.14 * sin(t - k));
        q = abs(spin2(tilt) * (q - shift));
        q += sin(q.yx * 3.4 + t) * .029;
        float seam = abs(q.y + 0.07 * sin(q.x * 5.3 + k));
        joint = min(joint, seam);
        thickness += (0.21 / (1.0 + k)) * cos(4.1 * q.x - 3.7 * q.y + flow.z * 0.48);
        flare += bell(seam - 0.066, 0.024) * (0.15 + 0.065 * k * snapLight());
        q *= 1.52;
    }
    float hue = .42 * thickness + .061 * sin(t) + .16 * layer;
    float light = 0.5 + 0.5 * sin(q.x * 4.3 + q.y * 1.5 + t);
    float shade = smoothstep(.16, .83, light);
    // Let the folded panes fall back into shadow between the hot seams.
    float depth = smoothstep(0.018, 0.21, joint);
    vec3 pane = dye(hue) * (.009 + .38 * shade * shade + .19 * note() * shade);
    // Broader cut-glass planes reflect a single moving softbox. Each
    // seam breaks the reflection before the next plane picks it up.
    float sweep = facet.x * .64 - facet.y * .78 + q.x * .23 - q.y * .22;
    float reflection = bell(sweep - .61 - .35 * sin(t + motif.x * 6.28), .086);
    float shadow = smoothstep(.16, .63, facet.x + .21 * facet.y);
    pane *= (.19 + .52 * depth) * shadow;
    pane += glintColour(dye(hue)) * reflection * shadow * (.16 + .49 * timbre.x + .4 * note());
    vec3 bevel = dye(hue + 0.29) * (flare + 0.51 * bell(joint - 0.034, 0.018));
    float body = mix(1., arrange.x, music());
    return (pane * (.25 + .75 * body) + bevel * (.24 + .48 * body) * shadow) * smoothstep(.0, .026, joint);
}

vec3 kaleidoLight(vec2 uv) {
    vec2 p = plane(uv);
    vec2 motion = backingTravel().xy;
    vec3 c = vec3(0.0);
    float distanceZ = 2.5;
    for (int i = 3; i >= 1; --i) {
        float layer = floor(motion.x) + float(i);
        float z = float(i) - fract(motion.x);
        vec4 glass = kaleidoLayer(p, layer, z);
        if (glass.w > 0.001) {
            vec3 local = kaleidoPane(glass.xy, layer);
            float shade = 1.0 - 0.68 * bell(glass.z - 0.08, 0.08);
            c = mix(c, local * shade * (1.28 - 0.21 * z), glass.w);
            distanceZ = mix(distanceZ, z, glass.w);
        }
    }
    float dt = min(0.05, tm.y);
    vec2 back = spin2(dt * (0.16 * backingMotion() + 0.22 * note())) * p;
    float delta = dt * motion.y;
    back *= distanceZ / max(0.12, distanceZ + delta);
    vec3 old = echoAt(0.5 + back / vec2(aspect(), 1.0), 5.6);
    // Retain a caustic when the mirrors turn, but let dark glass occlude
    // it instead of accumulating a uniformly bright layer under the cuts.
    vec3 paneLight = c * (.65 + .25 * level() + .16 * thump() + .21 * cue.x);
    return max(old * exp(-dt * (3.4 + 3.7 * travel.z)), paneLight);
}

// Slivers of raised glass grow from a curved seam inside each folded
// sector. Each has a tapered point and two differently refracting faces.
// The first face rises with its band. A loose cap falls with the peak.
vec3 kaleidoCut(vec2 uv, vec2 q, vec3 pane) {
    vec4 flow = backingDrift();
    float strip = 8.6 * q.x + 0.74 * q.y + 0.84 * sin(q.y * 4.3 + 0.53 * flow.y);
    float index = floor(strip);
    float x = fract(strip) - 0.5;
    float band = mod(index * 5.0, 24.0);
    vec3 v = voice(band / 23.0);
    float pitch = pitchAt(int(mod(band, 12.0))) + .34 * chordTone(band);
    float seed = hash12(vec2(index, floor(fx.z * 1024.0)));
    float root = q.x * 0.16 + 0.073 * sin(3.2 * q.x - 0.48 * flow.x) - 0.02;
    float y = (q.y - root) / (0.23 + 0.12 * q.x);
    float rise = y + 0.12 * (seed - 0.5);
    float lift = 0.084 + 0.72 * v.x + 0.11 * v.z + 0.08 * pitch + .16 * arrange.z;
    float peak = max(lift, 0.084 + 0.72 * v.y + 0.08 * pitch);
    float across = abs(x + 0.045 * rise);
    float side = 0.39 - 0.14 * rise - across;
    float cap = lift - rise - 0.51 * across;
    float foot = rise + 0.13 - 0.39 * across;
    float sd = min(min(side, cap), foot);
    float aa = clamp(0.56 * (fwidth(strip) + 2.4 * fwidth(y)), 0.007, 0.24);
    float zone = smoothstep(0.19, 0.52, q.x) * (1.0 - smoothstep(0.09, 0.23, aa));
    zone *= smoothstep(0.18, 0.71, 0.69 + 0.26 * cos(4.3 * q.x - 0.63 * flow.x) + 0.56 * v.z);
    float mask = smoothstep(-aa, aa, sd);
    float shadow = smoothstep(-0.21 - aa, -aa, sd);
    float ridge = fineLine(x + 0.067, 0.014, aa) * (0.014 / (0.014 + aa));
    float bevel = fineLine(sd - 0.028, 0.026, aa) * (0.026 / (0.026 + aa));
    float tip = smoothstep(-aa, aa, 0.093 - abs(peak - rise + 0.105) - 0.34 * across);

    // Displace the image beneath the two faces in opposite directions.
    // The bright edge travels with the cap. The dark edge cuts into the
    // moving pattern below, even when two adjacent shards rise together.
    vec2 g = vec2(dFdx(strip), dFdy(strip));
    g.y *= hist.w > 0.5 ? 1.0 : -1.0;
    float face = smoothstep(-aa, aa, x + 0.067);
    vec2 refraction = g / max(length(g), 0.00001) / vec2(aspect(), 1.0);
    refraction *= (face - 0.5) * (0.026 + 0.089 * lift);
    vec3 under = textureLod(prevTex, fbUV(uv + refraction), 0.0).rgb;
    vec3 pigment = dye(0.31 * q.x + 0.15 * seed + 0.056 * flow.w);
    vec3 cut = glintColour(pigment);
    float aimLight = 0.5 + 0.5 * sin(2.1 * flow.y - index * 0.91);
    float reflection = mix(aimLight, 1.0 - aimLight, face);
    vec3 glass = under * (0.035 + 0.98 * reflection * reflection) + pigment * (0.036 + 0.43 * v.x) * reflection;
    glass += cut * (0.23 + 0.88 * v.z + 0.38 * note()) * ridge;
    glass += pigment * (0.12 + 0.51 * v.x + 0.51 * v.z) * bell(cap, 0.094);
    vec3 c = mix(pane * (1.0 - 0.87 * shadow), glass, mask);
    c += cut * bevel * (0.17 + 0.45 * reflection + 0.33 * v.z);
    c += cut * tip * (0.065 + 0.54 * v.y + 0.99 * v.z);
    return mix(pane, c, zone);
}

vec3 kaleidoTrace(vec2 uv, vec3 base, vec4 glass, float z) {
    // Smooth hairline refractions inside the larger facets.
    vec4 flow = backingDrift();
    vec2 q = glass.xy;
    vec2 u = abs(spin2(0.48 * sin(flow.z * 0.38)) * (q - 0.36));
    float caustic = 8.6 * u.y + 1.5 * cos(5.7 * u.x - flow.y) + 0.24 * flow.z;
    caustic += 0.30 * sin(27.4 * u.x + 11.6 * u.y + flow.x);
    float width = fwidth(caustic);
    float d = abs(fract(caustic) - 0.5);
    float hair = bell(d, 0.026 + width) * (0.026 / (0.026 + width));
    float split = bell(d - 0.109, 0.059 + width) * (0.059 / (0.059 + width));
    vec3 edge = dye(0.32 * q.x + 0.043 * flow.z);
    vec3 sparkle = glintColour(edge);
    // Larger shadows recur across the finer cuts. Tilt one set of
    // mirrors into the light while the adjacent glass turns away.
    float relief = 0.5 + 0.5 * sin(7.5 * q.y + 3.1 * q.x + 0.47 * flow.x + 0.36 * cos(caustic));
    vec3 pane = base * (.34 + .52 * smoothstep(.03, .28, d)) * (0.23 + 0.86 * relief)
              + (sparkle * hair + edge * .24 * split) * (.10 + .5 * snapLight() + .31 * note());
    float aa = fwidth(glass.z);
    float rim = fineLine(glass.z - 0.044, 0.013, aa);
    float reveal = 1.0 - smoothstep(1.1, 2.0, z);
    // Two bands of reflected light on opposite sides of the raised lip.
    float depth = glass.z - .14 - .038 * sin(14. * q.y + flow.y + .48 * motif.y);
    float spread = .017 + .019 * arrange.z;
    vec3 glint = edge * fineLine(depth + spread, .016, aa)
               + glintColour(edge) * fineLine(depth - spread, .013, aa);
    float groove = smoothstep(.0, .28, glass.z);
    float beam = .5 + .5 * cos(13. * q.y - 2.4 * flow.y + q.x * 6.);
    float solo = music() * (1. - arrange.x);
    // Catch the light on the raised lip at the instant the turn lands.
    float landing = cue.z * music() * backingMotion() * (1. - smoothstep(.0, .26, tm.z));
    vec3 prism = kaleidoCut(uv, q, pane) * (.36 + .64 * groove) * (1. - .42 * solo);
    prism += glint * (.12 + .68 * beam * beam + melody.w + .38 * abs(melody.z)) * music() * reveal;
    prism += sparkle * rim * reveal * (.28 + .61 * beam + .41 * strike() + .37 * solo + .58 * melody.y
                                    + landing * (.47 + .85 * beam));
    return prism;
}

vec3 kaleidoSharp(vec2 uv, vec3 base) {
    vec3 c = base * 0.57;
    float camera = backingTravel().x;
    for (int i = 2; i >= 1; --i) {
        float layer = floor(camera) + float(i);
        float z = float(i) - fract(camera);
        vec4 glass = kaleidoLayer(plane(uv), layer, z);
        float fade = 1.0 - smoothstep(1.53, 2.0, z);
        c = mix(c, kaleidoTrace(uv, base, glass, z), glass.w * fade);
    }
    // Opposite edges catch the same moving light through every layer.
    // Hand it to the next pair on the beat even as a pane passes the eye.
    float turn = mod(beat.x, 8.) + kaleidoTurn();
    vec2 p = spin2(.25 * PI * turn + 6.28 * motif.x) * (plane(uv) - kaleidoEye());
    float catchLight = bell(p.y, .026 + .24 * abs(p.x));
    float lit = cue.z * music() * backingMotion() * (1. - .76 * arrange.w);
    float landing = 1. - smoothstep(.0, .34, tm.z);
    return c * (1. + lit * (catchLight * (1.34 + 1.17 * landing) - .18));
}
