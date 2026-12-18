// Spectral. Each thread carries its own band of the real spectrogram.
// Scroll former notes along both sides of a travelling, folded seam.
// The live bar tips stand over a succession of earlier beats. Looking
// down the seam, near crests overtake distant ones and pass below us.
vec3 spectralWake(vec2 ray, float width, float t) {
    float position = backingTravel().x * 1.43;
    vec2 focus = vec2(.15 + .065 * sin(.48 * position), .13 * sin(.62 * position + t));
    vec3 sum = vec3(0.);
    for (int j = 6; j > 0; --j) {
        float planeId = floor(position) + float(j);
        float z = .69 * (planeId - position);
        float bank = .26 * sin(planeId * .72 + t) + .13 * travel.w + .35 * motif.z;
        vec2 q = spin2(bank) * (ray - focus) * z;
        q.y += .093 * cos(planeId * .92) + .21 * leadAt(.37 * z);
        float index = 23. * (.5 - q.y / width);
        float bin = floor(index + .5);
        float offset = index - bin;
        float band = clamp(bin / 23., 0., 1.);
        float amp = spectrumAt(band, min(3.9, .45 * z * tscale()));
        float bend = .079 * sin(.34 * index + planeId * 1.22 + .26 * backingDrift().y);
        float h = q.x + .39 + bend + .061 * cos(planeId * 1.72);
        float top = .023 + .15 * amp;
        float px = .84 * z / res.y;
        float tip = bell(h - top, .007 + px) * bell(offset, .21);
        float body = smoothstep(-.037, .0, h) * (1. - smoothstep(top - .009, top, h));
        float line = bell(offset, .105 + min(.21, px * 13.));
        float sheet = bell(h, .007 + px);
        float fade = smoothstep(.16, .43, z) * (1. - smoothstep(2.4, 4.12, z));
        fade *= (1. - smoothstep(11., 12., abs(index - 11.5))) / (.63 + .54 * z);
        vec3 hue = dye(.44 * band + .07 * planeId + .042 * backingDrift().y);
        sum *= 1. - .68 * body * fade;
        sum += hue * fade * (.20 * sheet + amp * (1.23 * tip + .55 * line * body));
    }
    return sum;
}

// Print the 24 reeds at the beat and carry the impression down the
// reverse side of the fold. Each point samples just the nearest rank.
// As the samples in the history texture get older, the read position
// advances with them, holding each chord in place on its own rank.
vec3 spectralPrint(float s, float band, float lane, float px, vec3 tint) {
    float spread = .16 + .056 * aim.w + .09 * arrange.y - .076 * arrange.w;
    spread *= .51 + .49 * backingMotion();
    float distanceInBeats = -s / spread;
    float index = floor(distanceInBeats - tm.z + .5);
    float age = index + tm.z;
    float seconds = 60. / clamp(tm.w, 48., 210.);
    float amplitude = spectrumAt(band, max(0., age * seconds - .032));
    float y = distanceInBeats - age;
    // Close up the spaces on the approach to a peak. The return
    // fans the ranks apart, revealing the older notes underneath.
    float tip = .042 + .32 * amplitude;
    float aa = .7 / (res.y * spread);
    float face = smoothstep(-.05 - aa, .035 + aa, y) * (1. - smoothstep(tip - .07, tip + aa, y));
    float wire = bell(lane, .13 + px);
    float edge = bell(y - tip, .047 + aa) * bell(lane, .22 + px);
    float gate = smoothstep(.0, .29, age) * (1. - smoothstep(2.6, 3.92, age));
    gate *= (1. - smoothstep(3.35, 3.88, age * seconds)) * cue.z * music();
    float power = (.13 + .87 * arrange.x) * (.36 + .64 * level()) * amplitude;
    return tint * gate * power * (.67 * face * wire + 1.65 * edge) / (1. + .44 * max(0., age));
}

vec3 spectralThreads(vec2 ray, bool fine, float depth, float t, float width) {
    float backing = backingMotion();
    vec4 flow = backingDrift();
    vec2 p = spin2(.15 * depth) * ray * exp(.95 * depth);
    p.x += .185 * depth;
    // The front of the fold is a bank of reeds. Each note pushes out
    // a new tip while its reflection travels down the underside.
    float span = p.y / width;
    float bend = .082 * sin(6. * span + .44 * flow.x) + .028 * sin(11. * span + t + motif.x * 6.28);
    float seam = p.x + bend + .061 - .064 * fx.x;
    // Warp the old threads more than the live edge. Keeping the two
    // coordinates attached avoids sliding the reeds across their roots.
    float rear = smoothstep(.11, .77, abs(seam));
    p.y += rear * (.14 * sin(4.1 * seam + t) + .033 * sin(9. * seam - flow.y));
    seam += rear * .087 * sin(5.5 * p.y + t);
    float age = min(abs(seam) * (2.8 - aim.w), 3.94);
    float f = .5 - p.y / width + .035 * sin(6. * seam + flow.z);
    f += sin(11. * f + t) * (.012 + .017 * flex.x * backing);
    float row = f * 23.;
    float k = floor(row + .5);
    float band = clamp(k / 23., 0., 1.);
    // At A4 the lead plays reed ten. Each octave spans about 2.65
    // more of the analyzer's log-spaced frequency bins. Keep the
    // overtones separate so a glissando sweeps across several tips.
    float fundamental = 9.55 + 2.86 * atanh(clamp(melody.x, -.96, .96));
    float lead = bell(k - fundamental, .77) * melody.y;
    float harmonic = bell(k - fundamental - 2.65, .85) * melody.y;
    float strike = lead + harmonic * (.22 + .62 * motif.y);
    // Two banks of twelve reeds carry a chord above the live FFT.
    // Instrument families light different registers of the bank.
    vec4 part = playing();
    vec4 reg = (band - vec4(.34, .52, .69, .86)) * 8.;
    float section = dot(part, exp(-reg*reg)) + lowPart() * bell(band-.12, .13)
                  + backingParts.x * bell(band-.61, .095);
    section += drumPart() * bell(band-.92, .09);
    float tone = chordTone(k);
    strike += .26 * tone + .33 * section + .93 * spot.x * bell(k-fundamental-3.*spot.y-1.8*spot.z, 1.6);
    float wave = bell(band + .97 * log(max(.001, arrange.y)), .15) * sqrt(arrange.y);
    float solo = max(spot.x, music() * (1. - backing));
    float amp = spectrumAt(band, age);
    amp = mix(amp, bandAt(band), .56 * bell(age, .17));
    float before = spectrumAt(band, age + .09);
    float spark = max(0., amp - before);
    float phase = fract(row + .5) - .5 + .36 * (.46 - amp);
    float px = max(.01, min(.28, fwidth(row) * .59));
    float w = .019 + .58 * px + .048 * amp * amp;
    float gate = smoothstep(-.5, 1., row) * (1. - smoothstep(22., 23.5, row));
    gate *= .26 + .74 * exp(-age * .65);
    vec3 colour = dye(.43 * band + .26 * seam + .04 * flow.y);
    vec3 other = dye(.27 * band + .61 + .036 * flow.y);
    float head = bell(seam, .05 + .073 * thump());
    float pulse = bell(abs(seam) - 1.46 * ages.x / tscale(), .081) * rhythm.y;
    float brightness = (.21 + 2.4 * amp * amp + 2. * spark) * (.54 + head + .5 * pulse + .33 * snapLight());
    // Break each band into note-length knots, leaving holes between
    // attacks even on sustained or heavily compressed passages.
    float earlier = spectrumAt(band, age + .18);
    float stitch = .5 + .5 * cos(11. * amp - 5. * earlier + k * 1.5 + 6. * age);
    brightness *= .18 + .82 * stitch * stitch + .72 * spark;
    float ridge = bell(phase, w * (fine ? 1. : 1.9));
    vec3 c = colour * (ridge + .15 * bell(phase, .38)) * brightness;
    float sparks = 1.2 * spark + .66 * note() + .47 * snapLight();
    c += other * bell(phase - .23, .046 + px) * sparks * (.54 + amp);
    // Foreshorten the tips at the receding end. The same 24 bands
    // drive the near filaments and their time-displaced reflections.
    float z = 1. + .53 * span * sin(.83 * t) + .10 * cos(8. * span - t);
    float s = seam / max(.56, z);
    float lane = row - k;
    float limit = smoothstep(-.51, -.18, row) * (1. - smoothstep(23.18, 23.51, row));
    vec3 v = voice(band);
    // Let the bank spring up from its print, then press back into the
    // seam. Heard hits can throw either register higher between beats.
    float stamp = cue.z * music() * backing;
    float stroke = smoothstep(.0, .21, tm.z) * (1. - smoothstep(.27, 1., tm.z));
    float drum = mix(kickEnv(), snareEnv() * keyCol.a, smoothstep(.21, .71, band));
    drum *= music() * (.13 + .87 * backing);
    float lengthScale = .31 + .096 * aim.w + .068 * cue.x + .079 * motif.w;
    lengthScale *= 1. - .45 * arrange.w + .35 * arrange.y;
    lengthScale *= (.28 + .72 * backing) * (1. + .54 * stamp * motionRate() * (stroke - .5));
    lengthScale += .185 * drum;
    lengthScale += .28 * wave + (.23 + .17 * melody.w) * strike;
    float tip = .014 + v.x * lengthScale;
    float crest = .014 + v.y * lengthScale;
    float shaft = smoothstep(-.049, .006, s) * (1. - smoothstep(tip - .01, tip + .004, s));
    float lift = s / max(tip, .027);
    float axis = lane - (.081 + .091 * strike) * sin(2.3 * lift + 6. * band - flow.y);
    float profile = bell(axis, .245 - .082 * smoothstep(.2, 1., lift));
    float fibre = bell(axis + .12, .023 + px) + .32 * bell(axis - .19, .023 + px);
    float crown = bell(s - tip, .006 + .007 * v.z) * bell(axis, .17 + px);
    float cap = fineLine(s - crest - .019, .003, .86 / res.y) * bell(lane, .134 + px);
    float ripple = bell(s + .43 * tip, .013) * bell(lane, .16 + px);
    float throat = bell(s, .024) * bell(lane, .39);
    float energy = .26 + .67 * v.x + .51 * v.z + .29 * tone + .34 * section;
    vec3 core = dye(.35 * band + .076 * motif.x + .46 * s + .088);
    vec3 sparkCol = glintColour(core);
    vec3 reed = core * (shaft * profile * (.39 + .47 * v.x) + .23 * throat + .36 * ripple);
    float reflection = pow(.5 + .5 * sin(14. * band - flow.z * 2.4 + s * 17.), 5.);
    reed += sparkCol * (crown * 2.24 + cap * (.35 + 1.37 * v.y) + shaft * fibre * (.25 + .64 * reflection));
    // Sculpt a rounded bank of polished reeds. A moving source catches
    // the bevel as each frequency rises, leaving the far side in shade.
    float curved = clamp(axis * 3.8, -1., 1.);
    float normalZ = sqrt(max(.0, 1. - curved * curved));
    float incidence = .76 * sin(5. * band - .74 * flow.y) + .19 * motif.z;
    float highlight = fineLine(curved - incidence, .12, 1.8 * px) * normalZ;
    float fluteLight = .61 + .55 * normalZ + .42 * incidence * curved;
    reed *= mix(1., fluteLight, shaft);
    float stop = smoothstep(.003, .03, s) * (1. - smoothstep(.65, 1.04, lift));
    reed += sparkCol * highlight * shaft * (.46 + .77 * v.x + .55 * note());
    reed += core * normalZ * stop * (.17 + .53 * thump()) * v.x;
    float rail = bell(s, .003 + .75 / res.y);
    float baseGlint = bell(s + .065 * v.y, .029) * bell(lane, .24);
    reed += core * (rail * (.21 + .51 * v.z) + baseGlint * (.27 + .57 * v.x));
    // A sliding highlight runs up the reed to the falling cap, where
    // the next octave catches it. The shadow beneath stays attached.
    float lightPos = 1. - melody.w + .23 * cos(13. * band + t);
    // The light runs from the tips back to the base of the reeds,
    // meeting the new print at the seam just as the beat turns over.
    lightPos = mix(lightPos, stroke, stamp);
    float shine = bell(lift - lightPos, .15) * profile * shaft;
    float flute = .46 * profile * shaft + 1.7 * shine + crown + cap;
    vec3 ivory = glintColour(dye(.63 + .23 * band + .23 * motif.x));
    reed *= 1. - .39 * solo;
    // When the pitch estimate fades, let the actual sounding reeds
    // carry the solo. An unknown pitch must not select the centre bin.
    float played = bell(k - fundamental, 1.32) * timbre.y;
    float fallback = smoothstep(.34, .94, max(v.x, amp)) * (.31 + .56 * v.z);
    float soloVoice = mix(fallback, played, smoothstep(.0, .34, melody.y)) * solo;
    reed += ivory * (3.3 * strike + wave + 1.34 * soloVoice) * (flute + .14 * shaft);
    reed += ivory * (stamp * (shine * 1.46 + .74 * throat * bell(min(tm.z, 1. - tm.z), .19))
                    + drum * (.49 * profile * shaft + .91 * crown));
    energy += .56 * soloVoice;
    // Space behind the tips keeps a falling crest separate from the
    // sustained note underneath, even at the brightest part of the song.
    float shade = smoothstep(.0, .17, abs(s)) * (1. - .92 * shaft);
    float distanceFade = .044 + .32 * shade + .15 * rear;
    float gap = smoothstep(-.044, .053, s) * (1. - smoothstep(crest + .02, crest + .23, s));
    vec3 old = c * gate * distanceFade * (1. - .89 * gap) * (1. - smoothstep(.34, .51, abs(lane)));
    old *= (1. - .67 * solo) * (1. - .62 * bell(axis - .28, .22) * shaft);
    float trail = bell(band - .41 - .16 * leadAt(age), .046) * melody.y;
    old += ivory * trail * gate * ridge * (.11 + 2. * solo) * smoothstep(.11, .26, -s);
    if (fine) {
        vec3 memory = spectralPrint(s, band, lane, px, mix(other, ivory, .54));
        return old * (.29 + .32 * motif.w) + (reed * energy + memory) * limit;
    }
    vec3 halo = core * (.39 * shaft + .78 * bell(s - tip, .041)) * bell(axis, .32);
    return old + halo * energy * limit;
}

vec3 spectralScene(vec2 uv, bool fine) {
    float t = backingDrift().w * .43 + fx.z * 6.28;
    vec2 ray = spin2(.21 * sin(t * .71) - 1.46 + .17 * sin(.62 * backingTravel().x)) * plane(uv);
    float width = clamp(.88 * aspect(), .6, 1.98);
    // The front crest travels underneath the eye as the next one rises
    // from the distance. The wake keeps moving through the handoff.
    float phase = fract(.82 * backingTravel().x);
    vec3 nearBank = spectralThreads(ray, fine, -phase, t, width);
    vec3 farBank = spectralThreads(ray, fine, 1. - phase, t, width);
    vec3 c = mix(nearBank, farBank, smoothstep(.21, .94, phase));
    if (fine) return c + spectralWake(ray, width, t) * (1. - smoothstep(.04, .35, luma(c)))
                      * (.81 - .67 * music() * (1. - arrange.x) + .32 * motif.y);
    vec2 eddy = vec2(sin(uv.y * 17. + backingDrift().w), cos(uv.x * 14. + backingDrift().y));
    vec2 back = uv + .085 * tm.y * mix(1., bedPath.w, rhythm.w) * eddy;
    back -= (uv - .5) * min(tm.y, .05) * backingTravel().y * .72;
    return max(c * .35, echoAt(back, 10.1));
}
