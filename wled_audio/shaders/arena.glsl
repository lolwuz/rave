// Recursion. Follow a complex quadratic orbit. The spectrum changes the
// trap rather than the exponent, keeping the fine structure continuous.
vec2 complexRoot(vec2 z) {
    vec2 pair = sqrt(max(vec2(0.), .5 * (length(z) + vec2(z.x, -z.x))));
    return vec2(pair.x, z.y < 0. ? -pair.y : pair.y);
}

vec4 recursionOrbit(vec2 z, vec2 k, float zoom, float t) {
    float orbit = .47 + .13 * sin(.93 * drift.x + 6.28 * motif.x) + .066 * flex.x;
    float lead = .16 * leadAt(.0) + .093 * leadAt(.21);
    float turn = .44 * drift.y + .94 * motif.y;
    float body = mix(1., arrange.x, music());
    vec2 trap = vec2(5.);
    float age = 0., stripe = 0., slope = 0.;
    float footprint = max(zoom / res.w, .0001);
    int count = upTo(24);
    for (int j = 0; j < count; ++j) {
        float rr = dot(z, z);
        if (rr > 9.) break;
        // Beyond one pixel, suppress chaotic flicker and let the echo carry the detail.
        float coverage = 1. / (1. + footprint * 3.);
        vec2 d = abs(vec2(rr - orbit, z.y - lead + .24 * sin(4. * z.x + turn)));
        d += .16 * footprint + float(j) * .0019;
        trap = min(trap, d);
        stripe += coverage * cos(z.x * 9. - z.y * 6. + t);
        slope += coverage * sin(5. * z.y + z.x * 4.1 + t * .6) / (1. + .17 * float(j));
        age += coverage;
        footprint *= max(.1, 2. * sqrt(rr));
        z = vec2(z.x * z.x - z.y * z.y, 2. * z.x * z.y) + k;
    }
    float colour = .022 * age + .023 * stripe + .14 * score.w;
    float glint = exp(-trap.y * (46. + 22. * body - 12. * flex.z));
    float lace = exp(-trap.x * 22.);
    float detail = .5 + .5 * sin(1.47 * age + stripe * .93 + .76 * drift.z);
    // Keep height independent of feedback. The orbit makes shelves that
    // can block light from reaching the valley behind them. Where a note
    // climbs a shelf, a short vein of light runs along its contour.
    float terrace = .5 + .5 * sin(.91 * slope + .41 * age - .29 * drift.x);
    float band = clamp(.48 + .039 * stripe + .12 * sin(.39 * slope), 0., 1.);
    vec3 v = voice(band);
    float rim = exp(-abs(terrace - .32 - .26 * v.x) * 37.);
    float relief = clamp(.10 + .47 * terrace + .13 * detail + .22 * lace + .12 * glint + .12 * v.x, .0, 1.);
    relief = mix(.29 + .48 * glint + .14 * terrace, relief, body);
    vec3 c = dye(colour) * (.006 + .087 * pow(detail, 4.) + .66 * lace * lace);
    // Let a hit light just the part of the orbit that carries its note.
    // Global gain here would hit again in the bloom and hide the valleys.
    float sweep = pow(.5 + .5 * cos(4. * slope + 7. * band - drift.y * 1.8), 3.);
    c += dye(.22 + colour) * rim * (.11 + v.z * .73) * (.48 + .74 * sweep);
    c *= .12 + .88 * body;
    vec3 tracer = mix(dye(.49 + colour), keyCol.rgb, .33 * (1. - body));
    c += tracer * glint * (.39 + .49 * v.x + .47 * snapLight() * sweep + .92 * melody.y);
    // Follow the winding path rather than screen distance. In a sparse
    // bar the illuminated stratum becomes the only moving contour.
    float pulse = bell(.056 * age + .61 * log(max(.001, arrange.y)), .061) * sqrt(arrange.y);
    float ember = pulse * lace + glint * (.68 * melody.w + .28 * arrange.z + .42 * sweep);
    c += mix(tracer, vec3(music()), .48) * ember;
    c *= (.66 + .33 * level() + .21 * flex.x);
    return vec4(c, relief);
}

vec3 recursionLight(vec2 uv, out float relief) {
    vec2 p = plane(uv);
    float t = .19 * drift.w + 6.28 * fx.z;
    vec2 centre = .144 * vec2(sin(t * 1.53), cos(t * 1.2));
    centre += vec2(.15 * motif.z, .059 * (leadAt(.33) + leadAt(.55)));
    vec2 q = spin2(.72 * t + .31 * sin(t) + .11 * travel.x) * (p - centre);
    q /= max(.61, 1. - .55 * q.y);
    vec2 k = vec2(-.749 + .043 * sin(t * 1.27 + motif.x * PI), .139 + .084 * cos(t * .91));
    // A preimage of a repelling fixed point stays on the Julia boundary.
    // Diving towards it keeps finding smaller detail as the music speeds up.
    vec2 beta = .5 * (vec2(1., 0.) + complexRoot(vec2(1., 0.) - 4. * k));
    vec2 focus = complexRoot(-beta - k);
    focus = -complexRoot(-focus - k);
    focus = complexRoot(focus - k);
    focus = -complexRoot(-focus - k);
    focus = -complexRoot(focus - k);
    q += .019 * (sin(q.yx * 5. + drift.y * .43) - sin(drift.y * .43)) * (1. + fx.x);

    // Join successive magnifications from the inside out. At a wrap the
    // incoming scale is precisely the outgoing scale, in both directions.
    float phase = fract(.39 * travel.x + .17);
    float zoom = (1.52 + .16 * flex.w - .072 * aim.w + .31 * motif.w - .25 * arrange.w) * exp2(-2.2 * phase);
    float r = length((p - centre) / vec2(aspect(), 1.));
    float seam = phase - .43 * min(r, 1.);
    float blend = smoothstep(.18, .56, seam);
    vec4 field = vec4(0.);
    if (blend < 1.) field = recursionOrbit(focus + zoom * q, k, zoom, t);
    if (blend > 0.) {
        float inner = zoom * exp2(2.2);
        field = mix(field, recursionOrbit(focus + inner * q, k, inner, t), blend);
    }
    relief = field.a;
    vec2 offset = spin2(-.12 * tm.y) * (p - centre) * exp(-tm.y * (.59 * travel.y + .22 * thump()));
    vec2 back = .5 + (centre + offset) / vec2(aspect(), 1.);
    return max(field.rgb, echoAt(back, 9.2 + 5. * (1. - arrange.x)));
}

vec3 recursionSharp(vec2 uv, vec4 field) {
    float t = .46 * drift.w + 6.28 * fx.z;
    vec2 size = vec2(aspect(), 1.);
    vec2 p = plane(uv);
    // A short, oblique ray through the height in the light buffer's alpha.
    // Interpolate the first crossing of the surface rather than snapping
    // between steps when the virtual camera crosses the ridge.
    vec2 eye = vec2(.65 * sin(t + .64 * travel.x) + fx.x * .37, .47 * cos(.74 * t + .47 * travel.x));
    vec2 stepUV = (eye - p) * ((.043 + .014 * aim.w + .018 * motif.w) / 5.) / size;
    vec4 sample0 = field;
    vec2 hit = uv;
    float last = 1. - field.a;
    for (int i = 1; i <= 5; ++i) {
        vec2 at = uv + float(i) * stepUV;
        vec4 tap = textureLod(prevTex, fbUV(at), 0.);
        float delta = 1. - float(i) * .2 - tap.a;
        if (delta <= 0.) {
            float blend = last / max(.0001, last - delta);
            hit = at - (1. - blend) * stepUV;
            sample0 = mix(sample0, tap, blend);
            break;
        }
        last = delta;
        sample0 = tap;
    }
    // Sweep a grazing source round the shelves. Long shadows tighten on
    // the kick, while the opposing light catches fine treble ridges.
    float angle = t * 1.44 + 2.6 * motif.z;
    vec2 lampDir = vec2(cos(angle), sin(angle));
    vec2 px = 1.24 / res.zw;
    vec2 dx = vec2(px.x, 0.), dy = vec2(0., px.y);
    vec4 lo = texture(prevTex, fbUV(hit - dx));
    vec4 hi = texture(prevTex, fbUV(hit + dx));
    float below = texture(prevTex, fbUV(hit - dy)).a;
    float above = texture(prevTex, fbUV(hit + dy)).a;
    vec3 n = normalize(vec3(vec2(lo.a - hi.a, below - above) * res.w, 51.));
    float shade = texture(prevTex, fbUV(hit + .031 * lampDir / size)).a - sample0.a;
    float shadow = 1. - .76 * smoothstep(.032, .37, shade - .11 * thump());
    vec3 l = normalize(vec3(lampDir, .41 + .33 * thump()));
    float sun = max(dot(n, l), 0.);
    float shine = pow(max(dot(n, normalize(l + vec3(0., 0., 1.))), .0), 22.);
    float edge = min(1., length(hi.rgb - lo.rgb));
    vec3 foil = dye(.11 + sample0.a * .48 + .12 * motif.x);
    float lines = sample0.a * 15. + .27 * drift.z;
    float contour = bell(fract(lines) - .5, .067) * (1. - smoothstep(.04, .39, fwidth(lines)));
    vec3 stone = sample0.rgb * (.18 + 1.08 * sun + .13 * flex.y);
    float crest = bell(sample0.a - .29 - .51 * ages.x / tscale(), .046) * rhythm.y;
    stone += foil * (edge * (.64 + .47 * strike()) + .17 * contour * sun + .72 * crest * contour);
    stone += glintColour(foil) * shine * (.42 + .65 * snapLight());
    // Catch the skyline with a cold backlight. Occlusion at two
    // distances separates large cliffs from the etched relief.
    float ridge = textureLod(prevTex, fbUV(hit - .059 * lampDir / size), 0.).a;
    float cavity = max(.0, .5 * (ridge + sample0.a + shade) - sample0.a);
    float grazing = pow(1. - n.z, 3.) * max(.0, -dot(n.xy, lampDir));
    vec3 side = mix(accCol.rgb, foil, .44);
    stone += side * grazing * (.32 + .68 * timbre.z + .49 * arrange.z) * music();
    // A ridge in a narrow pool of light stays in focus while the strata
    // fade into mist beyond it. The player pulls the focus uphill.
    float ridgeY = p.y + .22 * sin(2.1 * p.x + t) - .18 * leadAt(.29);
    float focus = bell(ridgeY, .21 + .15 * motif.w);
    float fog = smoothstep(.036, .58, ridgeY) * (.54 + .35 * (1. - sample0.a));
    vec3 lit = stone * shadow * exp(-3.4 * cavity) + sample0.rgb * .071;
    float edgeLight = bell(sample0.a - .63, .064) * (1. - n.z) * focus;
    lit += glintColour(foil) * edgeLight * (.13 + .34 * melody.y + .33 * timbre.w);
    lit *= .34 + .82 * focus;
    return mix(lit, dye(.11) * .042, fog);
}
