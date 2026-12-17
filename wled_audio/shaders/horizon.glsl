// Horizon. A low travelling camera facing two banks of kinetic lights.
// The back line carries the spectrum, with the lead playing across it.
// The floor reflects the same performance with a longer, broken exposure.
vec2 horizonView(vec2 uv) {
    float lateral = .054 * sin(.42 * travel.x) + .064 * motif.z;
    float rise = .35 + .047 * travel.w + .031 * arrange.w;
    return vec2((uv.x - .5) * aspect() - lateral, uv.y - rise);
}

float horizonScale() {
    return clamp(aspect() * .82, .59, 1.07) * (1. + .105 * travel.w + .04 * flex.x);
}

// Each followspot has a moving head and a fixed foot. A narrow bright
// core illuminates a much wider volume of airborne dust. The two sides
// meet on a held note, then swing outward as the arrangement opens.
vec3 horizonRig(vec2 p) {
    float t = .49 * drift.w + 6.28 * fx.z;
    float sweep = .5 + .5 * sin(.87 * t + 6.28 * motif.x);
    float open = .24 + .48 * motif.w + .28 * arrange.x - .29 * arrange.w;
    float beatTurn = .5 + .5 * cos(.5 * barPhase());
    float pickup = score.y > 0. ? smoothstep(.32, 1., score.y) : .0;
    float bearing = .47 * leadAt(.0) + .20 * motif.z + .16 * sin(t);
    vec3 outLight = vec3(0.);
    vec3 mainCol = dye(.17 + .13 * motif.x);
    vec3 rimCol = dye(.55 + .17 * motif.x);
    float y = max(p.y, 0.);
    for (int j = 0; j < 12; ++j) {
        float side = j < 6 ? -1. : 1.;
        float n = mod(float(j), 6.);
        float lane = n * .2;
        float foot = side * (.098 + .113 * n);
        float toe = p.x - foot;
        float band = abs(lane - .11 * side);
        vec3 v = voice(band);
        float converge = -1.86 * foot + bearing;
        float fan = side * (-.33 + lane * 1.35) + .48 * bearing;
        float angle = mix(converge, fan, clamp(open * (.69 + .61 * sweep), 0., 1.));
        angle += side * .17 * cos(t * 1.7 + .83 * n) + .22 * fx.x;
        angle = mix(angle, bearing - 2. * foot, .7 * arrange.w);
        float d = (toe - y * angle) * inversesqrt(1. + angle * angle);
        float width = .004 + y * (.043 + .069 * v.x + .028 * arrange.z);
        float cone = bell(d, width);
        float beam = bell(d, width * .27 + .001);
        float haze = bell(d, width * 3.9);
        float sweepHit = bell(lane - beatTurn, .19);
        float light = (.15 + .85 * arrange.x) * (.15 + .61 * v.x + .61 * v.z);
        light += (.41 * snapLight() + .24 * note() + .45 * motif.w + .30 * pickup) * sweepHit;
        light += (1. - smoothstep(.1, .61, lane)) * (.68 * melody.y + .41 * melody.w);
        vec3 tint = mix(mainCol, rimCol, smoothstep(.02, .78, lane));
        float scatter = .46 * cone + .10 * haze + (.37 + .46 * v.z + .26 * thump()) * beam;
        outLight += light * tint * scatter / (1. + 2.4 * y);
        float flare = bell(toe, .016) * bell(y - .012, .023) + .15 * bell(toe, .069) * bell(y, .055);
        outLight += glintColour(tint) * flare * light;
    }
    return outLight;
}

// The musicians' line at the far end of the room. One narrow emitter
// per band on either wing. Offset the two ranks in pitch and depth.
vec3 horizonRank(vec2 p, bool fine) {
    float spread = .77 + .16 * motif.w;
    float x = abs(p.x) / spread;
    float index = x * 24.;
    float slot = floor(index);
    float lane = fract(index) - .5;
    float band = clamp(slot / 23., 0., 1.);
    vec3 v = voice(band);
    float pitch = leadAt(.94 * band);
    float focus = bell(band - .36 - .33 * pitch, .098) * melody.y;
    float passage = bell(band + .88 * log(max(.001, arrange.y)), .133) * sqrt(arrange.y);
    float span = .44 + .61 * arrange.x + .42 * motif.w;
    float arch = .036 + .078 * (.5 + .5 * cos(7. * band - .77 * drift.y + motif.x * 6.28));
    float height = .019 + span * (.24 * v.x + arch * (.24 + v.x) + .145 * focus + .186 * passage);
    float px = fine ? 1. / res.y : 1. / res.w;
    float dist = p.y - height;
    float edge = smoothstep(-.006, .008, p.y) * (1. - smoothstep(-px, px, dist));
    float core = bell(lane, (fine ? .055 : .12) + 10. * px);
    float soft = bell(lane, .31);
    float lit = (.21 + .86 * v.x + .63 * v.z + focus + passage);
    float slat = smoothstep(.20, .34, abs(lane));
    float crowns = bell(dist, .002 + px) * bell(lane, .23);
    float separation = max(.0, v.y - v.x) * .17;
    float point = bell(dist - separation - .011, .0014 + px) * bell(lane, .087);
    vec3 colour = dye(.13 + .36 * band + .06 * motif.x);
    vec3 bar = colour * edge * ((.91 * core + .21 * soft) * lit + .14 * v.x * (1. - slat));
    bar *= .76 + .31 * smoothstep(.0, height, p.y);
    bar += glintColour(colour) * (crowns * lit + point * (v.y + .58 * snapLight()));
    return bar * (1. - smoothstep(.92, 1., x)) * (.22 + .78 * arrange.x + focus);
}

vec3 horizonLight(vec2 uv) {
    vec2 p = horizonView(uv) / horizonScale();
    p.y = abs(p.y);
    float t = drift.w * .22;
    float smoke = fbm(p * vec2(3.9, 6.7) + vec2(t, -t * .75));
    vec3 rig = horizonRig(p);
    float lead = p.x - .29 * leadAt(.0) - .084 * sin(t);
    vec3 key = dye(.12 + .083 * motif.x);
    vec3 light = rig * (.48 + .97 * smoke);
    light += horizonRank(p, false) * .46;
    light += key * bell(p.y, .105) * (.14 + .19 * thump() + .08 * note()) * (.4 + smoke);
    light += glintColour(key) * bell(lead, .046 + .29 * p.y) * exp(-4.3 * p.y)
           * (.26 + .60 * melody.y + .57 * note() + .4 * snapLight());
    return light * (1. - smoothstep(.36, 1.02, p.y));
}

// Looking down at a plane, the apparent separation of floor lights
// increases as they approach the camera. Perspective-correct highlights
// run along polished seams in the direction of the bass.
vec3 horizonFloor(vec2 p, vec2 uv, float scale) {
    float y = max(.008, -p.y);
    float z = .31 / (y + .046);
    vec2 floorPos = vec2(p.x * z, z + travel.x * 2.4);
    float grain = vnoise(floorPos * vec2(11., 147.));
    float rough = vnoise(floorPos * vec2(3.7, 26.)) - .5;
    vec2 bend = vec2(.115 * rough + .023 * (grain - .5), .141 * (grain - .5)) * y;
    vec2 image = uv + (bend + vec2(0., 2. * y)) * scale / vec2(aspect(), 1.);
    float blur = .019 * y * scale / aspect();
    vec3 reflection = textureLod(prevTex, fbUV(image), 0.).rgb * .54;
    reflection += .23 * textureLod(prevTex, fbUV(image - vec2(blur, 0.)), 0.).rgb;
    reflection += .23 * textureLod(prevTex, fbUV(image + vec2(blur, 0.)), 0.).rgb;
    reflection += horizonRank(vec2(p.x, y) + bend, false) * .58;
    float depth = smoothstep(.014, .12, y);
    reflection *= (.87 - .67 * depth) * (.28 + 1.37 * grain);
    float slot = abs(floorPos.x) * 4.9;
    float lane = floor(slot);
    float line = bell(fract(slot) - .5, .012 + .58 * fwidth(slot));
    float wave = fract(floorPos.y * .53 + lane * .11) - .5;
    float stride = bell(wave, .063) * (1. - smoothstep(.04, .26, fwidth(floorPos.y)));
    vec3 v = voice(clamp(lane * .15, .0, 1.));
    vec3 light = dye(.26 + lane * .037);
    reflection += light * line * depth * (.063 + stride * (1.73 * v.x + v.z + thump()));
    return reflection;
}

vec3 horizonSharp(vec2 uv, vec3 base) {
    float scale = horizonScale();
    vec2 p = horizonView(uv) / scale;
    vec3 stageLight = base * .84 + horizonRank(p, true);
    stageLight += dust(uv, base) * (.43 + .64 * timbre.z);
    vec3 floorLight = vec3(0.);
    if (p.y < .01) floorLight = horizonFloor(p, uv, scale);
    vec3 c = mix(floorLight, stageLight, smoothstep(-.008, .004, p.y));
    float seam = bell(p.y, .0012 + .76 / res.y);
    float chase = bell(abs(p.x) - .87 * ages.x / tscale(), .17) * rhythm.y;
    vec3 foot = dye(.16 + .28 * abs(p.x));
    c += glintColour(foot) * seam * (.34 + .8 * chase + .79 * thump());
    // The front row runs from centre to wings, lighting one pool at
    // a time. A bass return sends the entire row towards the viewer.
    float podium = p.y + .018 + .047 * p.x * p.x;
    float lampX = abs(p.x) * 10.;
    float cone = bell(fract(lampX) - .5, .15) * bell(podium, .0055 + .46 / res.y);
    float pool = bell(fract(lampX) - .5, .39) * bell(podium + .019, .042);
    float runner = bell(abs(p.x) - .92 * ages.y / tscale(), .13) * cue.z;
    float hits = .57 * chase + .44 * runner + .62 * arrange.y * arrange.y;
    c += (1.92 * glintColour(foot) * cone + .24 * foot * pool) * hits * arrange.x;
    return c;
}
