// Bassline. The pluck sits just to the right of centre. Each bend travels
// outwards at a fixed speed in song time, carrying the pitch behind it.
vec2 strandPoint(int i) {
    vec4 p = bassTrace[i >> 1];
    return (i & 1) == 0 ? p.xy : p.zw;
}

vec2 strandAt(float x) {
    float a = min(46.999, abs(x) * 70.);
    int i = int(a);
    // A cubic spline avoids corners and shimmer at large pitch jumps.
    vec2 p = strandPoint(max(0,i-1)), q = strandPoint(i);
    vec2 r = strandPoint(i+1), s = strandPoint(min(47,i+2));
    float f = fract(a), m = 1.-f;
    return (p*m*m*m + q*(4.-6.*f*f+3.*f*f*f) +
            r*(4.-6.*m*m+3.*m*m*m) + s*f*f*f)/6.;
}

vec3 bassLight(vec2 uv) {
    float game = wallfx3.w;
    float t = mix(.55*drift.w + .35*travel.x, tm.x*.64, game);
    float groove = cue.z * sin(2.*PI*tm.z);
    float hit = max(kickEnv(),attack());
    float backing = mix(bedPath.z,1.,game);
    float x = uv.x - .56;
    float d = abs(x);
    float phi = 6.283 * fx.z;
    vec2 sampleNote = strandAt(x);
    float pulse = max(bassCue.y, performance.x);
    float lift = clamp(audio.x * .8 + .5 * sampleNote.y + .2 * kickEnv(), 0., 1.);
    float voiceLead = orchestra.z;
    float sn = max(snareEnv(),kit.x), solo = movement.y;
    float drum = performance.w+.6*kit.y;
    float openness = .016*kit.w+.014*orchestra.x+.018*movement.z;
    float spread = .035 + .015*backing + .012*groove + .018*arrange.y + .047*.25 + .056 * lift + .024 * orchestra.w + .02 * ensemble.z + openness + .025*movement.w;
    float turn = sin(6.7*x - t + phi + .3*groove + .42*song.z) + .42*cos(12.*x+t*.8);
    float angle = (13.+2.*kit.w)*x + t + .7*orchestra.y + .4*movement.x + .55 * sin(7.*x-t);
    angle += .66 * rootTurn() + .42 * players.y + .53 * players.w;
    angle += .32 * players.x * sin(23.*x - t) + .21 * drumPart();
    spread += .025 * (backingParts.x + players.z) + .015 * lowPart();
    float bow = sin(PI * (uv.x+.04)) * .045;
    float pitch = .17 * sampleNote.x + .02*drum*cos(25.*d-7.*t);
    float centre = .48 + bow + .086*turn + pitch + .055*orchestra.x*x;
    // Without a saved timeline the sound's low bands flex the same instrument.
    centre += .075 * (1.-bassCue.x) * (spectrumAt(.08, d*1.6)-.4);
    float bend = (bassCue.w*.025 + performance.x*.042) * cos(36.*d-t*5.) * exp(-4.*d);
    centre += bend;
    // Motion follows the live spectrum when the stored part drops out.
    float spectral = voice(uv.x).x-.35;
    centre += .032*spectral*(1.-.7*sampleNote.y) + .022*groove;
    centre += .055*melody.x*melody.y*cos(7.*x) + .04*(arrange.y-song.z);
    centre += (.048*hit-.032*sn)*cos(16.*x)*(.5+.5*cue.w);
    centre += .064 * soloLift() * cos(9.*x-t);
    float y = uv.y-centre;
    float twist = cos(angle);
    spread = max(.016, spread) * (.6+.4*backing);
    float width = spread * (.24 + .76*abs(twist));
    float glow = exp(-abs(y)*8.);
    vec3 a = showTint(keyCol.rgb);
    vec3 b = showTint(fillCol.rgb);
    vec3 c = showTint(accCol.rgb);
    vec3 dye = mix(a,b,.5+.48*sin(6.*x+t*.53+phi+movement.x*2.));
    dye = mix(dye,showTint(pal(bassCue.z+.18*x)),.25*bassCue.w);
    vec3 rim = mix(c, a, .5+.5*cos(angle*.56));
    float phase = 1.65*t - 14.*d;
    float flare = (.16 + 1.3*pulse) * exp(-d*20.) + .42 * pow(.5+.5*cos(phase*2.), 8.);
    float strength = (.19+.58*lift+.52*sampleNote.y) * (1.-.19*voiceLead);
    strength *= 1.+.25*solo+.14*kit.z+.26*hit+.18*sn;
    strength *= mix(1., .34 + .92*performance.x + .7*performance.y + .3*performance.w, game);
    strength *= 1.-.5*performance.z;
    vec3 col = dye * (.13 * glow + .018 * exp(-abs(y)*2.));
    // A fan of filaments wraps around the main line, crossing at the nodes.
    float pixel = 1. / max(200., res.w);
    for (int j=0; j<11; ++j) {
        float s = float(j)*.2 - 1.;
        float edge = spread*s*twist + .015*sin(phase + 2.7*s) * (1.-s*s);
        edge += .012*ensemble.x*sin(54.*x-4.*t+3.*s);
        edge += .012*ensemble.w*sin(angle*3.+s*5.);
        float e = abs(y-edge);
        float w = max(max(pixel, .58*fwidth(y-edge)), .0011 + .0013*(1.-abs(s)));
        float core = w*w / (e*e+w*w);
        vec3 hue = mix(dye,rim,.5+.5*s);
        col += hue * (.14+flare+.21*abs(s)) * (core + .065*exp(-e*64.));
    }
    float edge = abs(abs(y)-width);
    col += (.22+flare)*rim*exp(-edge*80.);
    float hot = exp(-abs(y)*150.)*(.46+.76*flare);
    col += hot * (dye + vec3(.4));
    // The vocal strand is independent of the low end. A held key leaves
    // a longer trail of motes than a hat, which lights them only briefly.
    float lineY = uv.y-.66-.11*sin(x*5.+t*.73)-.075*leadAt(d*2.);
    col += voiceLead * (c+.23) * (.8*exp(-abs(lineY)*320.)+.12*exp(-abs(lineY)*32.));
    vec2 lattice = vec2(x*aspect(),uv.y)*40. + vec2(-t*1.2,t*.4);
    vec2 cell = floor(lattice);
    float seed = hash12(cell);
    vec2 dust = fract(lattice) - .21 - .58*vec2(seed,hash12(cell+11.));
    float flicker = pow(.5+.5*sin(seed*100.+t*3.),4.);
    float mote = smoothstep(.57, .98, seed)*exp(-dot(dust,dust)*135.);
    col += rim*mote*(.1+flicker+hatEnv()+ensemble.y+.72*kit.z)*(.24+glow);
    float fans = abs(abs(uv.y-.5)-.49*d);
    col += c*exp(-fans*92.)*sn*.30;
    float beam = abs(fract(uv.x*24.)-.5);
    col += rim*ensemble.y*exp(-beam*28.)*glow*voice(uv.x).x*.45;
    col += (c+.25)*solo*exp(-abs(lineY+.08)*200.)*.9;
    float reply = y - .12 - .064*spot.y - .047*sin(angle*1.6 + spot.z);
    col += (a+.24) * spot.x * exp(-abs(reply)*142.) * (.92+.54*spot.w);
    float r = length(vec2(x*aspect(),y));
    col += c*exp(-abs(r-ages.x*.86)*94.) * kickEnv()*.46;
    col += (dye+.23)*pulse*exp(-16.*r);
    col *= strength * (.42+.58*sin(uv.x*PI));
    return col * mix(1.,.32+.68*smoothstep(.12,.34,abs(uv.x-.5)),game);
}

vec3 bassSharp(vec2 uv, vec3 base) {
    float x = uv.x-.56;
    vec3 veil = showTint(fillCol.rgb)*.016*max(0.,1.-length(uv-.5));
    float beam = exp(-abs(x)*82.) * exp(-abs(uv.y-.5)*5.);
    return base + veil + beam * showTint(accCol.rgb) * bassCue.y * .28;
}
