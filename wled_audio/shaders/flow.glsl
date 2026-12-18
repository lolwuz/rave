// Marble. A rake pulled through fresh pigment, then a pair of opposed
// currents. Work backwards to find the parcel of dye under each pixel.
vec2 rake(vec2 p, vec2 root, float turn) {
    vec2 d = p - root;
    return root + spin2(turn * exp(-6.3 * dot(d, d))) * d;
}

// A loaded brush leaves a second, thicker pigment on the surface. The
// head takes the new note and the comb behind it keeps the last phrase.
// The return stroke retraces the phrase on the other side of the rake.
float marbleStroke(vec2 p, float t) {
    p = spin2(.31 * sin(t) + .55 * motif.z + .26 * (motif.x - .5)) * p;
    float reach = .53 + .24 * motif.w - .27 * arrange.w + .14 * arrange.y;
    float u = p.x / reach;
    float age = .76 - .74 * u;
    float bend = .13 * sin(3.55 * u + 6.28 * motif.x)
               + .044 * sin(5.3 * u - 1.3 * t);
    float path = bend + .154 * leadAt(age) + .042 * melody.z * bell(u - .82, .28);
    vec4 part = playing();
    path += .061 * part.x * sin(13.*u-t) + .088 * rootTurn() * u;
    path += .12 * soloLift() * bell(u, .66) + .05 * backingParts.x;
    float d = p.y - path;
    // Take one beat to brush from one end of the phrase to the other.
    // A drum presses a thick dab into the wet paint wherever the nib is,
    // including between beats. The two currents carry the mark away.
    float support = backingMotion();
    float lock = cue.z * music() * support;
    // Let the brush rest against the far edge. The next stroke
    // carries the wet ridges with it as the drummer comes back in.
    float stroke = cos(PI * (mod(beat.x, 2.) + smoothstep(.02, .78, tm.z)));
    float head = mix(.63 * sin(.93 * t), .77 * stroke, lock);
    float hit = max(timbre.w, .79 * snareEnv()) * (.16 + .84 * support);
    float dab = bell(u - head, .21 + .12 * hit);
    float pressure = .031 + .027 * timbre.y + .036 * melody.w;
    pressure *= .38 + .86 * smoothstep(-.88, .43, u);
    pressure += dab * (.034 * lock + .067 * hit + .044 * part.y + .054 * spot.w);
    pressure += .027 * (part.z + spot.x) + .024 * lowPart() + .031 * dab * drumPart();
    float body = bell(d, pressure) + .54 * bell(d + 1.76 * pressure, .009);
    body += max(motif.y, arrange.y) * .71 * bell(p.y + path + .092, .019);
    float ends = 1. - smoothstep(.58, 1.08, abs(u));
    float load = 1.33 + 3.9 * melody.y + 9. * melody.w + 3.7 * arrange.z + 2.8 * note();
    return ends * body * (load * (1. - .63 * lock) + dab * (8. * lock + 23. * hit));
}

vec3 marbleLight(vec2 uv, out float leaf) {
    vec2 p = plane(uv);
    vec4 motion = backingDrift();
    vec2 flight = backingTravel().xy;
    float t = .38 * motion.w + 6.28 * fx.z;
    // The camera follows the two whirlpools in a shallow arc. Carry the
    // old pigment past the lens at a speed that depends on its thickness.
    vec2 axis = .14 * vec2(sin(.53 * flight.x + fx.z * 6.28), cos(.75 * flight.x));
    // Carry the chord through the pigment bed as the brush moves.
    axis += .061 * voicing.xy + vec2(.054 * players.w, .047 * spot.x);
    vec4 bed = texture(prevTex, fbUV(uv));
    float depth = bed.g;
    vec2 a = vec2(.37 * cos(t * 1.1), .26 * sin(t));
    vec2 b = vec2(-.43 * sin(.78 * t), .19 * cos(t * 1.67));
    float flow = mix(fx2.x, fx2.y, smoothstep(-.4, .4, p.x));
    float dt = min(.05, tm.y);
    // Let the pigment bed set when the backing drops away. The brush
    // keeps writing the lead in real time on the still surface.
    float stir = dt * motionRate() * (.046 + .954 * backingMotion());
    float zoom = flight.y * (.54 + .74 * depth + .38 * bed.a) - .72 * arrange.w + 1.51 * arrange.y;
    vec2 q = axis + (p - axis) * exp(-dt * zoom);
    // Drag just the raised paint in the direction of the stroke. Kick
    // and snare take turns pulling its edges into the opposed currents.
    float sweep = sin(PI * (mod(beat.x, 2.) + smoothstep(.02, .78, tm.z))) * cue.z * music();
    q.x += 1.18 * stir * sweep * bed.a;
    stir *= 1. + cue.z * music() * (.88 * abs(sweep) - .31);
    q = rake(q, a, -stir * (1.3 + .8 * audio.x + 3.2 * timbre.w));
    q = rake(q, b, stir * (1.5 + .81 * song.z + 1.4 * arrange.y + 2.9 * snareEnv()));
    q += stir * vec2(.095 * sin(p.y * 8. + t) - flow * .19, .092 * cos(p.x * 11. - t));
    vec2 back = .5 + q / vec2(aspect(), 1.);
    float keep = fluidHistory(uv, back);
    vec4 last = texture(prevTex, fbUV(back));
    if (dot(last.rgb, last.rgb) < .001) keep = 0.;
    float carried = last.a * keep * exp(-dt * (1.13 + .66 * abs(flight.y)));
    leaf = 1. - (1. - carried) * exp(-dt * marbleStroke(p - axis, t));
    // The material stores a continuous phase and two different rake
    // patterns. This keeps fine combs sharp after prolonged stirring.
    p = axis + (p - axis) * exp(-.59 * travel.w);
    p = spin2(.46 * sin(t) + .56 * score.w + .11 * flight.x) * p;
    p = rake(p, a, 2.2 + sin(t) + .24 * thump());
    p = rake(p, b, -2.54 - .72 * cos(t) - .16 * note());
    float tooth = p.x * 16. + sin(p.y * 6.7 + motion.y) + 1.34 * sin(p.x * 5.2 + t);
    float h = p.y * 1.08 + .132 * sin(tooth) + .076 * sin(.5 * tooth - t);
    h += .21 * sin(p.x * 4.1 + t) + .023 * cos(p.y * 14. + motion.x);
    vec3 fresh = .5 + vec3(.34 * sin(3. * h + .62 * t), .39 * cos(4. * h - .72 * t), .38 * cos(tooth * .5));
    float flowRate = (1.24 + .8 * note() + .44 * song.z) / (1. + .73 * abs(flight.y));
    return mix(fresh, last.rgb, keep * exp(-stir * flowRate));
}

// A lower current is visible through gaps in the pigment. Keep its
// motion in material coordinates so its fine veins turn with the rake.
vec3 marbleUnder(vec2 uv, float film, vec2 normal, float t) {
    vec2 shift = .059 * vec2(sin(t), cos(.79 * t)) + .031 * normal;
    float pos = backingTravel().x;
    vec2 q = .5 + (uv - .5) * (.79 + .18 * travel.w)
           + (shift + .081 * vec2(cos(.51 * pos), sin(.76 * pos))) / vec2(aspect(), 1.);
    vec3 sub = texture(prevTex, fbUV(q)).rgb;
    float thread = 5.2 * sub.b + 1.8 * sub.g + 1.43 * sub.r + .11 * backingDrift().z;
    float line = thread + .075 * sin(13. * thread + t);
    float spacing = fwidth(line);
    float stria = bell(fract(line) - .5, .088 + spacing) * .088 / (.088 + spacing);
    float mist = .5 + .5 * cos(6.28 * line);
    float glow = pow(.5 + .5 * sin(17. * sub.g - 3. * sub.b + 2. * t), 4.);
    vec3 dyeBelow = dye(.05 + .19 * sub.x + .16 * motif.x);
    float transmission = 1. - smoothstep(.015, .57, film);
    return dyeBelow * (.019 + .046 * mist + .21 * stria * (.33 + glow + .64 * note())) * transmission;
}

// Measure the slope of the broad pigment bed. Differentiating the tiny
// comb teeth instead makes an almost flat specular patch break up into
// single bright pixels as the stored half-precision values change.
vec2 marbleSlope(vec2 uv, vec4 weights) {
    float r = max(mix(.0056, .0039, smoothstep(720., 1620., res.w)), 1.25 / res.w);
    vec2 dx = vec2(r / aspect(), 0.), dy = vec2(0., r);
    vec4 x = surfaceSample(uv + dx) - surfaceSample(uv - dx);
    vec4 y = surfaceSample(uv + dy) - surfaceSample(uv - dy);
    return vec2(dot(weights, x), dot(weights, y)) / (2. * r);
}

vec3 marbleSharp(vec2 uv, vec3 base) {
    vec4 motion = backingDrift();
    float leaf = texture(prevTex, fbUV(uv)).a;
    vec4 weights = vec4(3.8, .83 + .66 * score.w, .16, .43);
    float x = dot(vec4(base, leaf), weights);
    x += .071 * sin(11. * x + motion.y) + .023 * sin(33. * x + motion.z);
    vec3 v = voice(base.z);
    float shift = .105 * flex.x + .028 * flex.z + .032 * flex.y;
    shift += .045 * v.x + .032 * v.y * sin(5. * base.y + motion.x);
    x += (.13 + .87 * backingMotion()) * shift + .09 * motion.x;
    float aa = max(fwidth(x), .0005);
    float broad = .5 + .5 * sin(x * 6.28);
    float lip = fineLine(fract(x) - .41, .02, aa) * .026 / (.026 + aa);
    float comb = bell(fract(x * 8.) - .5, .085) * (1. - smoothstep(.01, .052, aa));
    // Raking light reveals the raised lip curling over the pigment.
    // The light travels along each vein at a different speed.
    float t = .49 * motion.w + 6.28 * fx.z;
    vec2 gradient = marbleSlope(uv, weights);
    vec3 normal = normalize(vec3(gradient * cos(6.28 * x), 5.3));
    vec2 source = vec2(cos(t), sin(t));
    float facing = dot(normal.xy, source);
    float medium = smoothstep(.11, .77, broad);
    float scroll = 8.3 * base.y + 5.3 * base.z - .61 * motion.y;
    float shimmer = pow(.5 + .5 * cos(5. * scroll), 7.);
    float chisel = fineLine(fract(x) - .116, .042, aa);
    float glint = pow(max(.0, dot(normal, vec3(source * .8, .6))), 12.);
    vec3 tint = dye(.14 + .19 * base.z + .12 * motif.x);
    vec3 pearl = glintColour(dye(.56 + .11 * base.y));
    float gleam = .11 + .69 * snapLight() + .35 * note();
    vec3 colour = tint * (.013 + .33 * pow(broad, 3.) + .11 * comb * broad);
    colour *= .78 + .59 * facing + .31 * shimmer;
    colour += marbleUnder(uv, broad, normal.xy, t) * (.49 + .65 * arrange.x);
    colour += pearl * ((.41 + gleam + .38 * facing) * lip + gleam * comb * .18 * pow(1. - broad, 3.));
    vec3 gilt = mix(tint, showTint(accCol.rgb) * music(), .72);
    colour += gilt * ((.12 + .49 * shimmer + v.z) * chisel + glint * (.25 + .96 * v.z)) * medium;
    // A raised translucent stroke blocks the colour below. Its lit edge
    // is narrow on the uphill side and casts a soft shadow downstream.
    vec2 offset = source / vec2(aspect(), 1.);
    float shadow = textureLod(prevTex, fbUV(uv + offset * .027), 0.).a;
    float edge = leaf - textureLod(prevTex, fbUV(uv - offset * .009), 0.).a;
    float cover = smoothstep(.068, .56, leaf);
    float spill = smoothstep(.005, .21, max(shadow, leaf));
    colour *= (.24 + .29 * arrange.x + .23 * motif.w + .35 * spill)
            * (1. - .72 * max(shadow - leaf, 0.) - .48 * cover);
    vec3 foil = mix(dye(.62 + .21 * leaf + .12 * motif.x), gilt, .39);
    float seam = leaf * 7.6 + .11 * scroll;
    float width = fwidth(seam);
    float grain = bell(fract(seam) - .5, .079 + width) * .079 / (.079 + width);
    // Catch a narrow line of reflected light on one edge and let the
    // far face fall away into shadow as the raised stroke rolls over.
    float fold = smoothstep(-.14, .14, edge);
    float highlight = fineLine(leaf - .49, .041, fwidth(leaf)) * fold;
    colour += foil * cover * (.12 + .41 * fold + .31 * shimmer + (.86 + timbre.z) * grain);
    colour += pearl * highlight * (.42 + .83 * snapLight() + .49 * v.z);
    colour += (pearl + .32 * foil) * max(0., edge) * (2.1 + 1.7 * melody.w + 1.1 * arrange.y);
    return colour * (.62 + .5 * level() + .40 * thump());
}

// Phase. Two quadrature oscillators form an ellipse in the quiet parts.
// The harmonics unfold it into a Lissajous knot as more voices join.
float phaseJoint(vec2 v, float ph, float t) {
    vec2 a = acos(clamp(v, vec2(-1.), vec2(1.)));
    vec2 one = vec2(3. * a.x, 2. * a.y);
    float chord = .38 * motif.x + .21 * score.w + .14 * sin(t) + .27 * motif.y;
    float separation = .66 * sin(ph * .5);
    float ellipse = dot(v, v) - 2. * separation * v.x * v.y - .58 * (1. - separation * separation);
    float knot = cos(one.x + ph) - cos(one.y);
    float draw = smoothstep(.11, .83, .71 * backingMotion() + .29 * motif.w);
    return mix(ellipse * 2., knot + .19 * chord * cos(4. * a.y - ph), mix(.86, draw, music()));
}

// Each successive plane reads an older bass contour. Plane positions
// stay fixed in space, so reversing the camera retraces the same curves.
vec3 phaseRefrain(vec2 v, float ph, float t) {
    vec4 motion = backingDrift();
    float pos = backingTravel().x * 1.32;
    vec2 centre = vec2(.23 * sin(.38 * pos) + .11 * fx.x, .22 * cos(.29 * pos));
    vec3 echoes = vec3(0.);
    for (int j = 1; j <= 7; j++) {
        float k = floor(pos) + float(j);
        float depth = (k - pos) * .66;
        vec2 q = centre + (v - centre) * depth;
        q += .13 * vec2(cos(k * .62), sin(k * .4));
        q = spin2(.23 * k - .14 * pos) * q;
        float u = clamp(.5 + .31 * q.x + .14 * q.y, 0., 1.);
        float ago = depth * .46 * tscale();
        float row = hist.x - ago * hist.z;
        float bass = textureLod(histTex, vec2((.5 + 255. * u) / 256., (row + .5) / hist.y), 0.).a;
        float energy = spectrumAt(u, ago);
        q.y += .093 * (bass * 2. - 1.) + .048 * sin(7. * q.x + t - k);
        float f = phaseJoint(q, ph - .31 * k + 1.26 * leadAt(ago), t);
        float px = max(.012, .64 * fwidth(f));
        float mask = 1. - smoothstep(.83, .998, max(abs(q.x), abs(q.y)));
        float rib = bell(f, .017 + px) * .039 / (.039 + px);
        float arc = pow(.5 + .5 * cos(13. * u - 1.8 * motion.y - k), 6.);
        float beam = rib * (.58 + 1.75 * energy + arc) + bell(f, .16) * .085;
        float fog = smoothstep(.08, .53, depth) * (1. - smoothstep(2.7, 4.58, depth));
        echoes += dye(.09 * k + .46 * u + .068 * motion.z) * mask * beam * fog / (.57 + .62 * depth);
    }
    return echoes;
}

vec4 phaseSignal(vec2 frame, float depth, float ph, float t, bool fine) {
    float body = backingMotion();
    vec4 motion = backingDrift();
    vec2 v = spin2(-.18 * depth) * frame;
    v *= exp(.17 * flex.w - .093 * flex.x * body + .82 * depth);
    // The kick pulls the upper and lower lobes apart. The snare answers
    // across the waist. Leave the ellipse to the lead during a solo.
    vec2 pull = vec2(snareEnv(), kickEnv()) * music() * (.035 + .965 * body);
    v *= 1. - .23 * pull * max(vec2(.0), 1. - v.yx * v.yx);
    vec2 sampleX = traces(.5 + .44 * v.x);
    vec2 sampleY = traces(.5 + .44 * v.y);
    v += .047 * sin(4. * v.yx + vec2(t, -t));
    v += vec2(sampleY.y, sampleX.y) * (.038 + .066 * note()) * (.1 + .9 * body);
    v += vec2(sampleY.x, sampleX.x) * (.006 + .023 * snapLight()) * (.1 + .9 * body);
    // The high voice pulls one oscillator sharp. The other catches
    // up a fraction of a beat later, leaving knots at the crossings.
    float pitch = leadAt(.0);
    float late = leadAt(.24);
    // Hold the centre of a solo ellipse while its tilt follows
    // the note. Pull the knot sideways when the two lights meet.
    float reach = .26 + .74 * body;
    v.y -= .21 * pitch * reach;
    v.x -= .11 * late * reach;
    float pinch = bell(fract(tm.z + .42) - .5, .15) * cue.z * music() * body;
    v.x *= 1. + .17 * pinch * (1. - smoothstep(.05, .75, abs(v.y)));
    // Excite the two oscillators separately. The solo opens a tilted
    // ellipse while a chord shifts their relative phase.
    vec4 part = playing();
    ph += .58 * rootTurn() + .27 * voicing.w;
    v += .063 * sin(v.yx * vec2(8., 13.) + t) * part.xy;
    v *= 1. + vec2(.15 * part.z, .16 * part.w) - .16 * spot.x;
    v *= 1. - .054 * vec2(drumPart(), lowPart());
    v = spin2(.24 * motif.z + .42 * soloLift() + .18 * backingParts.x) * v;
    float dist = max(abs(v.x), abs(v.y));
    float f = phaseJoint(v, ph + reach * (.91 * (pitch - late) + .18 * (leadAt(.10) - late)), t);
    float aa = min(.11, max(.0001, fwidth(f) * .63));
    // Adapt the nib to the local slope. The crossing of two branches
    // should stay as sharp as the straight portion of the trace.
    float footprint = aa + min(.013, .77 * aa);
    float width = fine ? .003 + footprint : .021 + aa;
    float line = (fine ? fineLine(f, .003, footprint) : bell(f, width)) * min(1., .07 / width);
    // Two lights run along the glass in opposite directions and meet
    // on every beat. Shorten their path in a build, then send them to
    // the outer loops. Both their light and their wakes follow the curve.
    float u = .5 + .37 * v.x + .21 * v.y;
    float span = (.33 - .24 * arrange.w + .10 * arrange.y) * sin(PI * tm.z) * motionRate();
    float lock = cue.z * music() * body;
    vec2 gap = u - .5 + vec2(-span, span);
    vec2 dist2 = gap * gap;
    float wake = dot(exp(-76. * dist2), vec2(.74)) * lock;
    float heads = dot(exp(-860. * dist2), vec2(.81)) * lock;
    float twin = bell(abs(f) - .107 - .09 * note() - .22 * arrange.z - .10 * wake, width * .73);
    vec3 colour = dye(.26 * v.x + .12 * v.y + .26 + .087 * sin(t));
    float falloff = 1. - smoothstep(.89, 1., dist);
    vec3 trace = colour * (line * 1.63 + twin * (.28 + .67 * snapLight()) * body + bell(f, .16) * .15);
    if (fine) {
        // A travelling highlight picks out the near side of the loop.
        // The small filaments separate as the local note sounds.
        vec3 vce = voice(u);
        float gleam = pow(.5 + .5 * cos(15. * u - 3.2 * motion.y + 1.6 * v.y), 7.);
        float nearSide = .5 + .5 * cos(3.2 * v.y - 2.6 * v.x + t);
        float envelope = .066 + .27 * vce.x + .22 * arrange.y;
        float thread = bell(f - envelope * sin(24. * u + motion.z), .007 + aa);
        vec3 hotEdge = glintColour(colour);
        trace *= .58 + .53 * nearSide;
        trace += hotEdge * (line * (.43 + 2.5 * gleam) + thread * (.22 + .65 * vce.z));
        trace += colour * bell(f, .24) * (1.15 * gleam + .4 * vce.z);
        // Anisotropic highlights travel in opposite directions on
        // either side of the glass. The groove closes for a solo.
        float rim = .053 + .082 * body + .11 * arrange.z;
        float side = f / rim;
        float flute = bell(side, .76);
        float shine = bell(side + .53, .16 + aa / rim) * .048 / (.048 + aa);
        float along = .5 + .5 * cos(7.7 * v.y - 5.3 * v.x + 2.4 * motion.y - ph);
        vec3 counter = dye(.21 * u + .36 + .14 * motif.x);
        vec3 glass = mix(counter, hotEdge, along * along);
        trace += glass * (.14 * flute + .88 * shine) * (.31 + .76 * along + melody.w);
        float ball = bell(u - .51 - .39 * sin(2.4 * motion.y), .034) * bell(f, .067 + aa);
        trace += hotEdge * ball * (1. - lock) * (.71 + 1.64 * melody.w + 1.51 * vce.z);
        trace *= .73 + .33 * nearSide + .25 * melody.y;
    }
    trace *= 1. - .46 * lock + .62 * wake;
    trace += colour * wake * (.22 * bell(f, .31) + .64 * twin);
    trace += glintColour(colour) * heads * (1.62 * bell(f, .096 + aa) + .27 * bell(f, .21));
    return vec4(trace * falloff, .94 * bell(f, .35) * falloff);
}

vec3 phaseTrace(vec2 uv, bool fine) {
    vec4 motion = backingDrift();
    float pos = backingTravel().x;
    float t = .48 * motion.w + 6.28 * fx.z;
    vec2 p = spin2(.22 * cos(t * .71) + .11 * travel.w * backingMotion()) * plane(uv);
    float lean = .34 * sin(.56 * pos + .64 * t);
    vec2 frame = p / vec2(min(.38 * aspect(), .68), .347);
    frame /= max(.64, 1. - lean * p.x);
    float ph = 1.37 * motion.y - .173 * motion.x + .21 * flex.x * backingMotion();
    // Let the live curve pass the eye too. Its opacity holds back the
    // older loops wherever the front and back traces cross.
    float turn = fract(.88 * pos);
    vec4 front = mix(phaseSignal(frame, -turn, ph, t, fine),
                     phaseSignal(frame, 1. - turn, ph, t, fine), smoothstep(.16, .95, turn));
    vec3 c = front.rgb * (.81 + .52 * thump() + .49 * note() + .36 * snapLight());
    if (fine) c += phaseRefrain(frame, ph, t) * (1. - front.a) * (.48 + .54 * level() + .39 * note())
                  * ((.11 + .42 * backingMotion() + .71 * motif.w) * (1. - .76 * arrange.w) + .57 * arrange.y);
    return c;
}

vec3 phaseLight(vec2 uv) {
    vec2 p = plane(uv);
    vec4 motion = backingDrift();
    float dt = min(.06, tm.y);
    float stepTime = dt * (.08 + .92 * backingMotion());
    float roll = .41 * sin(.61 * motion.x) + .67 * snapLight();
    vec2 back = spin2(roll * stepTime) * p * exp(.13 * stepTime - .93 * dt * backingTravel().y);
    back += stepTime * .12 * sin(6. * p.yx + motion.w);
    vec3 last = echoAt(.5 + back / vec2(aspect(), 1.), 2.2 + 3.4 * (1. - backingMotion()));
    return max(last, phaseTrace(uv, false) * .58);
}

vec3 phaseSharp(vec2 uv, vec3 base) {
    return base * .33 + phaseTrace(uv, true);
}
