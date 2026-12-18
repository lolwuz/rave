// Afterimage. Write a narrow stroke of live signal into the light buffer,
// transport the old marks, then print the newest contour at display resolution.
vec2 inkCenter() {
    float ph = backingDrift().x * .53 + fx.z * 6.28;
    return vec2(.5 + .138 * sin(ph) + .045 * fx.x, .5 + .093 * cos(ph * .76));
}

// Keep the pitch trace continuous while the wider impressions recede.
// The return opens the silk on the attack, before the bed fills in.
float inkBacking() {
    return max(arrange.y, backingMotion());
}

// Print the new edge on the beat, open it quickly, then draw it back
// over the rest of the count. Both ends meet at zero speed on the wrap.
float inkRelease(float phase) {
    return smoothstep(0., .17, phase) * (1. - smoothstep(.17, 1., phase));
}

// A kick bows the middle down and lifts both ends. A snare flicks
// the ends in opposite directions. The first frame already moves,
// then the silk reaches full deflection in the next 20 to 30 ms.
vec3 inkDrums(float x) {
    vec4 age = vec4(ages.x, ages2.x, kicks.y, snares.y) / clamp(tscale(), .74, 1.26);
    vec4 a = (age + .008) * vec4(27., 36., 27., 36.);
    vec4 force = a * exp(1. - a);
    force.xz *= .34 + .29 * vec2(rhythm.y, .65) + .37 * smoothstep(.20, .66, kickBass.xy);
    vec2 push = min(vec2(1.15), force.xy + force.zw) * (music() * inkBacking() * motionRate());
    float bend = (.060 - .181 * bell(x, .36)) * push.x;
    bend += .119 * sin(6.7 * x) * push.y;
    return vec3(push, bend);
}

vec3 inkStroke(vec2 uv, bool fine, float depth) {
    vec2 p = (uv - inkCenter()) * vec2(aspect(), 1.);
    vec4 motion = backingDrift();
    float posZ = backingTravel().x;
    float t = motion.y * .83 + 6.283 * fx.z;
    float hit = thump(), clap = snapLight();
    float wind = flex.w * flex.w;
    float rise = max(aim.w, cue.x * .21);
    float open = .08 + .49 * max(.96 * wind, rise) + .11 * motif.w * sin(.63 * motion.x);
    float size = min(aspect() * .91, 1.) * (1. - .58 * wind + .12 * flex.x + .12 * cue.x);
    // Let the waveform double back on itself in two moving eddies. On
    // the drop both eddies switch direction as the old strokes unwind.
    float bank = .32 * sin(.67 * posZ) + .21 * depth + .48 * motif.z;
    vec2 q = spin2(bank) * p / max(.1, size);
    // Bank a ribbon across the viewing ray. Its high edge sweeps past
    // the camera while the low edge is still feeding ink into the depth.
    float planeDepth = exp(1.09 * depth);
    planeDepth *= 1. + .24 * sin(q.x * 2.4 * planeDepth + .72 * posZ);
    q *= planeDepth;
    vec2 root = vec2(.35 * cos(.74 * t + motif.x * PI), .19 * sin(motion.z) + .09 * leadAt(.37));
    float turn = .41 + .68 * motif.w + .3 * timbre.w;
    q = rake(q, root, (1.76 + rise * 1.27) * turn * sin(.61 * motion.x + .4));
    q = rake(q, -root, -2.17 * turn * cos(t * .73 + .65 * wind));
    q.x /= 1. + min(.61, max(0., aspect() - 1.) * .62);
    float r = length(q);
    float angle = atan(q.y, q.x + .00001);
    float a = angle - .35 * t - .27 * cue.z * sin(.25 * barPhase()) + 3.8 * r + 4.1 * wind * r;
    float petals = 4. + floor(3. * fx.z);
    float petal = a * petals + .25 * sin(t) + .37 * score.w;
    float pos = .5 + .48 * sin(a + .15 * t);
    float x = clamp(.5 + p.x / aspect(), 0., 1.);
    float u = mix(x, pos, open);
    vec2 sound = traces(u);
    float chord = pitchAt(int(min(11., floor(u * 12.))));
    float filament = sound.y * .022 + sound.x * (.004 + .01 * score.x);
    float bend = .086 * sin(7.7 * q.x + t) + .051 * sin(13. * q.x - .68 * t + score.w * 3.);
    float swing = cos(4.5 * q.x + .81 * t);
    float line = q.y - bend - .08 * sin(.45 * t) * q.x - .029 * cos(18. * q.x + t) * swing;
    float rosette = .286 + .088 * sin(petal) + .037 * sin(2. * petal + .52 * t)
                  + .016 * sin(3. * petal - .47 * t) + .012 * cos(a * 12.) * chord;
    float d = mix(line, r - rosette, open) - filament;
    float braid = mix(.065 * swing, -.065 - .063 * cos(petal - .58 * t), open);
    float d2 = d - braid + .014 * sound.y;
    float aa = (fine ? .85 / res.y : .83 / res.w) * planeDepth / max(size, .1);
    float width = aa + (fine ? .0012 : .0027) + .0013 * hit;
    float focus = .64 + .36 * cos(15. * u - 1.8 * t);
    float first = bell(d, width) + .26 * bell(d, 3. * width);
    float second = bell(d2, width * .8) * (.36 + .42 * focus + .66 * note());
    // The finale draws a second, counter-turning corolla inside the first.
    float inner = r - .165 - .055 * sin(petals * (angle + .26 * t - 3.4 * r)) + .66 * filament;
    float ring = bell(inner, width) * rise * smoothstep(.34, 1., song.y);
    float rim = bell(abs(d) - .019 - .018 * sin(26. * u + t), width * .69);
    float spark = rim * (.12 + clap + .32 * chord);
    vec3 col = dye(u * .39 + .061 * sin(t) + .19 * motif.x);
    vec3 light = lamp(led(u), col);
    vec3 c = (light * .6 + col) * first;
    c += (lamp(ledTop(1. - u), accCol.rgb) + music() * mix(fillCol.rgb, accCol.rgb, focus)) * second;
    c += mix(accCol.rgb, vec3(1.), .25) * music() * (spark + ring * 1.7);
    c *= .86 + .42 * hit + .44 * note() * focus + .47 * clap;
    // A pair of impressions peels away from the contour on each beat.
    // The folds release at different speeds. Gather them up against the
    // line in a build and let the next bass entrance pull them wide.
    float lock = cue.z * music();
    float peel = inkRelease(tm.z);
    float span = (.117 + .084 * focus) * (1. - .76 * arrange.w + .96 * arrange.y);
    float gap = abs(d) - span * (.08 + .92 * peel);
    float copy = bell(gap, width * 1.34) + .21 * bell(gap, .016 + width);
    c += mix(col, glintColour(col), focus) * copy * peel * lock * (.84 + .72 * hit + .53 * clap);
    if (fine) {
        float hair = bell(fract(d * 88. + .82 * cos(u * 18. + t)) - .5, .15);
        hair *= 1. - smoothstep(.18, .53, fwidth(d) * 88.);
        // A bank of narrow rays opens from the stroke, following the
        // winding coordinates of the ink. Lighter notes push a glint up
        // each ray and the crest continues travelling after the attack.
        float side = mix(1., -1., smoothstep(-.31, .31, sin(3. * t + q.x * 6.)));
        float height = sign(side) * (d + .71 * filament);
        float comb = u + .054 * sin(7. * q.x + .55 * motion.x) - .39 * height * sin(11. * u - t);
        float grain = comb * 41.;
        float bw = max(.001, .5 * fwidth(grain));
        float thin = bell(fract(grain) - .5, .045 + bw) * .045 / (.045 + bw);
        float ray = bell(fract(grain) - .5, .22);
        vec3 v = voice(.5 + .47 * sin(6. * comb + .56 * t));
        float swell = pow(.5 + .5 * sin(11. * u + motion.z), 3.);
        float plume = .031 + (.049 + .18 * swell) * v.x + .054 * chord;
        float flare = smoothstep(-.012, .012, height) * (1. - smoothstep(.0, plume, height));
        float shine = bell(height - plume - .067 * (v.y - v.x), .005 + aa);
        vec3 rayCol = dye(.81 * u + .09 * t + .26 + height * 1.82);
        float swept = (.33 + swell + .55 * v.z + .39 * chord) * side * side;
        vec3 rays = rayCol * swept * (flare * (1.22 * thin + .18 * ray) + 1.51 * thin * shine * v.y);
        return c + rays + music() * vec3(.22) * (first + second) * focus
             + (light + col * music()) * hair * bell(d, .041) * .27;
    }
    // Thin bright imprints alternate with faint ones. The intervening
    // darkness keeps individual ripples legible after several beats.
    float print = .5 + .5 * cos(2. * PI * tm.z);
    return c * mix(.24, .10 + .44 * print * print * print, lock)
         + .041 * bell(d, .036 + .022 * hit) * (light + col * music());
}

// The new contour appears in the hollow of the last one. Hand off
// between scales at the same rate as the transport of the older ink.
vec3 inkPlanes(vec2 uv, bool fine) {
    // Both depths of ink open together. Keep the centre pinned so a
    // kick or snare can still throw it independently of the beat.
    float swell = (inkRelease(tm.z) - .5) * cue.z * music() * smoothstep(.25, .95, inkBacking());
    uv -= (uv - inkCenter()) * vec2(.16, .40) * swell * motionRate();
    float phase = fract(1.09 * backingTravel().x + .08);
    float w = smoothstep(.08, .92, phase);
    return inkStroke(uv, fine, -phase) * (1. - w)
         + inkStroke(uv, fine, 1. - phase) * w;
}

// A travelling brush. Pitch lifts the contact point, then runs outwards
// through the folds of the silk. The two sides catch up at different times.
vec3 inkSilk(vec2 uv, bool fine, vec3 drums, out float occlusion) {
    float support = inkBacking();
    float solo = 1. - support;
    vec2 p = (uv - inkCenter()) * vec2(aspect(), 1.);
    vec4 motion = backingDrift();
    float t = .92 * motion.y;
    float x = p.x - .14 * sin(t * .53 + fx.z * 6.28);
    float path = abs(x) * (1.35 + .21 * sign(x));
    float line = leadAt(path);
    float turn = t + 6.28 * motif.x;
    vec4 part = playing();
    turn += .91 * rootTurn() + .57 * part.w;
    float roll = sin(4.6 * x + .93 * turn) + .41 * sin(10.3 * x - 1.17 * t);
    float offset = (.088 - .065 * solo) * roll + (.22 + .079 * solo) * line + .078 * motif.z;
    offset += .052 * sin(2. * x - .67 * t);
    offset += .034 * part.x * sin(22.*x-turn) + .055 * part.y * cos(9.*x+t);
    offset += .128 * soloLift() * bell(x, .41) + .053 * voicing.z;
    float ripple = 14. * x - motion.z * 2.7 + 4.1 * line;
    offset += (.012 + .010 * support + .05 * melody.w) * sin(ripple) + (.003 + .009 * support) * traces(uv.x).x;
    // The returning bass opens a moving lens in the strand. The middle
    // of the picture clears again while the outer edges still billow.
    float radius = -.58 * log(max(.001, arrange.y));
    float wave = bell(path - 1.6 * radius, .19) * sqrt(arrange.y);
    // Keep each travelling fold alive when the next drum lands.
    // A second kick can start at the centre as the first reaches the ends.
    vec4 k = (path - 3.1 * kicks / tscale()) / .156;
    vec4 s = (path - 4.2 * snares / tscale()) / .096;
    vec4 weight = .33 + .67 * smoothstep(.20, .66, kickBass);
    float kick = min(1., dot(exp(-k * k), weight)) * support;
    float arrival = min(1., dot(exp(-s * s), vec4(1.))) * support;
    float twist = cos(6.7 * x - turn + .54 * backingTravel().x + .83 * (line - leadAt(path + .19)));
    float span = .019 + (.108 + .10 * motif.w) * support + .24 * wave;
    // The fold starts in the middle and runs out to the ends. Apply
    // it before the drums so even a kick on the count can open the silk.
    float peel = inkRelease(fract(tm.z - .10 * smoothstep(0., 1., path)));
    span *= 1. + cue.z * music() * support * motionRate() * (.94 * peel - .54);
    span *= 1. - .82 * max(arrival, drums.y);
    span += .12 * kick + .11 * drums.x + .061 * (part.z + backingParts.x);
    span += .033 * lowPart() + .014 * drumPart() * (1.+cos(13.*x));
    span *= 1. - .62 * spot.x;
    float fold = twist * span * (.50 + .39 * sin(4. * x + t));
    float y = p.y - offset - .14 * wave * roll - drums.z;
    float d = y - fold;
    float aa = max(.62 / (fine ? res.y : res.w), .51 * fwidth(d));
    float focus = .5 + .5 * sin(ripple * .44 - 2. * t);
    float width = .0011 + .0013 * focus + .0017 * melody.w;
    float nib = fine ? fineLine(d, width, aa) : bell(d, width + aa);
    float glow = bell(d, .017 + .017 * wave) + .27 * bell(d, .077);
    vec3 silk = mix(dye(.24 * x + .03 * t + .28 * line), showTint(keyCol.rgb), .24 + .54 * solo);
    float flare = bell(path - .1, .32) * (.28 + 1.7 * melody.w + .62 * timbre.y);
    float power = music() * (.35 + .36 * melody.y + .68 * solo + wave + flare);
    occlusion = power * bell(d, .043);
    if (!fine) return silk * power * (.23 * nib + .059 * glow);
    vec3 c = (silk + .63 * glintColour(silk)) * nib * (1.1 + .94 * focus);
    c += silk * (.27 * glow + .31 * bell(d, .006 + aa));
    // Project the ruled surface between the live edge and an older one.
    // Fade unresolved filaments before they alias at the crossover.
    float spanY = 2. * fold + .11 * (line - leadAt(path + .27));
    float u = clamp(d * spanY / max(.000004, spanY * spanY) + 1., -.2, 1.2);
    float inside = smoothstep(-.02, .08, u) * (1. - smoothstep(.91, 1.02, u));
    inside *= smoothstep(.003, .014, abs(spanY));
    float phase = u * (8. + 5. * motif.y) + .42 * sin(9. * x - t + 2. * u);
    float thread = bell(fract(phase) - .5, .091) * (1. - smoothstep(.13, .57, fwidth(phase)));
    float sheen = pow(.5 + .5 * sin(12. * x + 3.9 * u - 2.3 * t), 4.);
    vec3 reverse = dye(.28 * x + .061 * sin(t * .74) + .35);
    // Let light run the length of the ribbon from a single touch.
    // The intake travels inward with the pickup, then out on the snare.
    float pinch = bell(path - .82 * (1. - arrange.w), .071) * arrange.w;
    float highlight = wave + .96 * arrival + pinch;
    vec3 weave = mix(reverse, silk, clamp(u, 0., 1.));
    float grazing = pow(1. - abs(twist), 3.);
    c += weave * inside * (.13 + .75 * thread) * (.41 + sheen + .88 * highlight) * (1. - solo);
    float fresnel = bell(d, .003 + aa) * (.91 * grazing + .68 * highlight);
    c += glintColour(silk) * (fresnel + .69 * highlight * bell(d, .025));
    // Fine fibres catch a different part of the same sweep.
    float strand = fineLine(d + spanY * .38, .00073, aa);
    c += weave * strand * (sheen + .91 * highlight) * (1. - solo);
    c += reverse * bell(d + spanY, .0011 + aa) * (.83 * (1. - solo) + wave);
    return c * power;
}

vec3 afterLight(vec2 uv) {
    vec2 p = (uv - inkCenter()) * vec2(aspect(), 1.);
    float r = length(p);
    float dt = min(tm.y, .06);
    vec4 motion = backingDrift();
    float speed = backingTravel().y;
    float support = inkBacking();
    vec3 drums = inkDrums(p.x);
    float spin = .36 * sin(motion.z * .42 + fx.z * 6.28) + .74 * song.z + .39 * aim.w;
    // Pull old ink back toward the singer when the drums fall away.
    float zoom = 1.26 * speed + .38 * thump() * support + .68 * cue.x - .43 * song.z + .94 * arrange.y;
    zoom -= .93 * (1. - support);
    vec2 velocity = spin * vec2(-p.y, p.x) / (1. + 2. * r);
    // Carry older impressions with the opening stroke. Balance the
    // short outward push with a slow inward drift over a whole beat.
    float stroke = bell(fract(tm.z + .42) - .5, .09) - .16;
    velocity += vec2(1.4, 4.4) * p * (stroke * cue.z * music() * motionRate() / tscale());
    // Carry the previous impressions through the impact. A snare
    // shears them sideways while a kick separates the two banks.
    velocity.x -= 3.6 * p.y * drums.y;
    velocity.y += 8. * drums.z + 3.2 * p.y * drums.x;
    // Follow the measured direction of the strip on either side of the picture.
    velocity.x += .26 * mix(fx2.x, fx2.y, smoothstep(-.16, .16, p.x));
    velocity += .12 * vec2(sin(p.y * 11. - motion.x), cos(p.x * 8. + motion.y * .64));
    velocity += .048 * vec2(sin(29. * p.y + p.x * 6. + motion.z), sin(19. * p.x - p.y * 6.));
    vec2 back = inkCenter() + (p * exp(-dt * zoom) - dt * support * velocity) / vec2(aspect(), 1.);
    // The half-life follows tempo. The pass is bounded even when the signal
    // stops moving, and stale ink clears on silence and the pre-drop breath.
    float body = mix(1., support * (.41 + .59 * motif.w), music());
    float cover;
    vec3 memory = echoAt(back, (1.45 + .22 * abs(speed)) / tscale() + 6. * (1. - body));
    vec3 fresh = inkPlanes(uv - vec2(0., drums.z), false) * body + inkSilk(uv, false, drums, cover);
    return min(vec3(6.), max(memory, fresh) + min(memory, fresh) * (.72 * dt));
}

vec3 afterSharp(vec2 uv, vec3 base) {
    // See the older ink at a different angle. Split the bright contour
    // from a dim, refracted image a little further below the surface.
    vec2 p = (uv - inkCenter()) * vec2(aspect(), 1.);
    vec4 motion = backingDrift();
    vec2 ray = spin2(-.21 - .14 * sin(motion.z * .37)) * p;
    ray *= 1.49 - .095 * flex.x + .39 * travel.w;
    ray += .059 * vec2(sin(motion.w * .81), cos(motion.x * .64));
    vec2 under = inkCenter() + ray / vec2(aspect(), 1.);
    vec3 echo = texture(prevTex, fbUV(under)).rgb;
    float edge = min(min(under.x, under.y), 1. - max(under.x, under.y));
    float gap = smoothstep(.012, .11, edge) * (1. - smoothstep(.01, .19, luma(base)));
    vec3 recess = echo * (.12 + .19 * note()) * gap;
    vec3 drums = inkDrums(p.x);
    vec3 liveInk = inkPlanes(uv - vec2(0., drums.z), true);
    float contrast = .31 + .21 * smoothstep(.04, .23, luma(base));
    float cover;
    vec3 silk = inkSilk(uv, true, drums, cover);
    float body = mix(1., inkBacking() * (.38 + .62 * motif.w + .24 * timbre.w), music());
    vec3 behind = (liveInk + recess + dust(uv, base) * (.35 + snapLight())) * body;
    return (base * contrast + behind) * (1. - .83 * min(1., cover)) + silk;
}
