// The light wall folds out into a room. Project a ray onto the back wall,
// side walls, floor or ceiling and keep one continuous coordinate system
// for all 16 patterns. During the pad game the surface stays completely flat.
vec3 panelRoom(vec2 uv, bool fine) {
    float game = wallfx3.w;
    float ph = barPhase();
    vec2 p = (uv - 0.5) * 2.0;
    float span = 0.635 + 0.047 * sin(ph * 0.125) + 0.035 * thump() - 0.24 * song.z + 0.14 * cue.x;
    vec2 ctr = vec2(0.06 * sin(ph * 0.25) + fx.x * 0.1, 0.035 * cos(ph * 0.125)) * (1.0 - song.z);
    vec2 ray = p - ctr * (1.0 - game);
    vec2 size = mix(vec2(span, span * 0.95), vec2(1.0), game);
    vec2 hit = abs(ray) / size;
    float depth = max(hit.x, hit.y);
    float z = 1.0 / max(depth, 1.0);
    float travel = 1.0 - z;
    vec2 at = ray * z / size;
    bool flank = hit.x > hit.y;
    if (depth > 1.0) {
        if (flank) at.x *= 1.0 - travel * 1.28;
        else at.y *= 1.0 - travel * 1.92;
    }
    float cols = mix(clamp(wallCols(), 48.0, 84.0), wallCols(), game);
    float rows = max(1.0, cols / aspect());
    vec2 g = 0.5 * vec2(cols, rows) * (at + vec2(1.0, 0.0));
    vec2 cell = floor(g) + 0.5;
    vec2 l = fract(g) - 0.5;
    vec3 tiles = wallTile(fine ? cell : g, cols, rows);
    float energy = music() * (1.0 - game);
    float orbit = abs(at.x);
    float crest = bell(orbit - ages2.z * 1.75 / tscale(), 0.11);
    vec3 hue = mix(fillCol.rgb, keyCol.rgb, 0.5 + 0.5 * sin(at.y * 3.14 - ph * 0.5));
    float sweep = bell(abs(at.y) - 0.65 * bandAt(orbit), 0.14);
    tiles += energy * hue * (0.012 + 0.050 * sweep + 0.047 * crest);
    float diagonalBank = bell(abs(at.y) - orbit, 0.105);
    float columns = 0.5 + 0.5 * cos(cell.x * 0.79 - ph);
    tiles += energy * accCol.rgb * (0.24 * diagonalBank * snapLight() + 0.13 * note() * sweep
                                    + 0.062 * strike() * columns * columns);
    tiles *= mix(1.0, (flank ? 0.69 : 0.42) * (0.56 + z * 0.44), smoothstep(0.99, 1.02, depth) * (1.0 - game));
    // Recessed LED lenses in banks of eight, with dark joins.
    float unit = max(1.0, res.x * size.x / (cols * z));
    float aa = 0.84 / unit;
    if (fine) {
        vec2 q = abs(l) - vec2(0.26);
        float mask = 1.0 - smoothstep(0.12 - aa, 0.12 + aa, length(max(q, vec2(0.0))));
        vec2 gap = abs(fract(g / 8.0) - 0.5);
        float seam = 1.0 - smoothstep(0.45, 0.50, max(gap.x, gap.y)) * 0.77;
        tiles = (tiles * (1.34 + 1.65 * exp(-dot(l, l) * 14.0)) + 0.003) * mask * seam;
    }
    if (game >= 0.999) return tiles;
    // The seams of the room carry a chase from the far wall towards
    // the audience. The snare catches the four diagonal strips.
    float x = max(0.0, depth - 1.0);
    float ring = fract(travel * 9.0);
    float flight = bell(travel - ages.x * 1.47 / tscale(), 0.039) * rhythm.y;
    float frame = bell(depth - 1.0, 0.009 + 1.3 / res.y);
    float strip = bell(abs(hit.x - hit.y) * z, 0.012);
    float slit = bell(ring - 0.5, 0.044 + 0.023 * song.z);
    float diagonal = 0.5 + 0.5 * sin(ph + 28.0 * travel + sign(p.x * p.y) * PI * 0.5);
    float rails = strip * (0.27 + diagonal + snareEnv()) + slit * (0.07 + 0.38 * flight + 0.24 * song.z);
    vec3 edge = mix(hue, accCol.rgb, 0.55 + 0.35 * flight);
    vec3 lamps = edge * (rails * smoothstep(0.0, 0.025, x)
                      + frame * (0.44 + 0.34 * crest + 0.55 * cue.x));
    float apron = 1.0 - smoothstep(0.0, 0.035, abs(depth - 1.0));
    tiles *= 1.0 - (1.0 - game) * 0.83 * apron;
    return tiles + lamps * energy * (0.65 + 0.58 * level());
}

// Glitch. Horizontal slices of the live waveform shear and smear in
// different directions. Pitch memory sets the length of each tear.
vec3 glitchSlice(vec2 uv, vec2 p, float layer, bool fine) {
    float t = drift.w;
    float body = mix(1., arrange.x, music());
    float tear = .008 + (.18 * snapLight() + .082 * note() + .14 * arrange.z) * body;
    float y = p.y + .039 * sin(3. * p.x + .71 * drift.x) * (.32 + song.z);
    float row = (y + .023 * sin(.65 * t)) * 37.;
    float line = floor(row);
    float salt = hash12(vec2(line, fx.z * 101. + layer));
    // Sample-and-hold: each strip reads a different moment of the
    // melody. A sparse passage locks the strips back into one signal.
    float history = clamp(abs(line) * .052, .0, 1.5);
    float signal = leadAt(history);
    float lock = bell(y - .27 * signal, .062 + .064 * melody.y);
    float ricochet = bell(abs(y) + .47 * log(max(.001, arrange.y)), .073);
    float lo = floor(y * 13. + .53 * sin(t * .44));
    float speed = sin(8. * lo + .84 * t + layer) + fx.x;
    float offset = .087 * speed * body + .12 * sin(y * 6. + t) + tear * (salt - .5) * 2.;
    offset += .38 * signal + .23 * ricochet * (salt - .5);
    float x = p.x + offset;
    float freq = .5 + .5 * sin(y * 8. + .17 * drift.y + .7 * salt);
    float amp = mix(spectrumAt(freq, .2 + .98 * abs(x)), bandAt(freq), .48);
    float ridge = .25 * sin(4. * y + drift.y) + .091 * cos(12. * y + .81 * t);
    float width = .11 + .09 * body + amp * .58 + thump() * .16;
    float u = (x - ridge) / width;
    float presence = bell(u, .61);
    float freqLine = .5 + .5 * sin((x - ridge) * (34. + 13. * salt) + 32. * amp);
    float ink = traces(clamp(.5 + .49 * u, 0., 1.)).y;
    float paint = bell(u - .38 * ink, .062 + .13 * salt) + (.062 + .32 * snapLight()) * pow(freqLine, 5.);
    float strength = .16 + .94 * amp + .46 * note() + .63 * snapLight();
    vec3 tint = dye(.4 + .33 * speed + .32 * amp + .16 * salt + .11 * layer);
    vec3 c = tint * strength * presence * (.045 + paint);
    // A streak of sound fractures into thin slivers of different depths.
    // Stagger the track speeds so the cuts shear past one another, even
    // while the centre of the waveform stands still.
    float lane = fract(row) - .5;
    float z = hash12(vec2(line * .47, fx.z * 31.7));
    float bank = floor(line / 4.);
    float dir = 2. * step(.5, hash12(vec2(bank, .64))) - 1.;
    float band = abs(fract((line + 24.) / 48.) * 2. - 1.);
    vec3 v = voice(band);
    float splitX = dir * (p.x + .26 * offset - .44 * ridge) / (.69 + .65 * z);
    float dx = splitX - .11 * sin(1.7 * t + bank);
    float endX = .11 + .59 * v.x + .16 * salt + .11 * snapLight();
    float lengthX = endX - dx;
    float mask = smoothstep(-.06, .105, dx) * smoothstep(-.002, .003, lengthX);
    float cut = smoothstep(.16, .43, z);
    float attackLight = .23 + .63 * v.z + .45 * snapLight() + .22 * note() + .31 * ricochet;
    vec3 foil = dye(.37 * z + .59 * band + .067 * drift.y);
    // A diagonal break in the data catches passing tones. Its upper
    // face mirrors the preceding layer, its lower lip casts a shadow.
    float joint = x - ridge + .16 * sin(y * 7. + motif.x * 6.28);
    float size = .016 + .04 * z + .08 * lock;
    float edgeLight = bell(joint, .004 + .94 / res.y);
    float bevelZone = smoothstep(-.006, .004, joint) * (1. - smoothstep(.7 * size, size, joint));
    float readout = .5 + .5 * cos(13. * y + drift.y + 3. * signal);
    vec3 tracer = glintColour(foil);
    c *= .29 + .71 * body;
    c += tracer * bell(joint, .028) * (.17 + .57 * lock + .4 * ricochet);
    if (fine) {
        float wire = bell(lane, .052 + 21. / res.y);
        float scan = .55 + .45 * sin(uv.y * res.y * 2.1);
        vec3 split = texture(prevTex, fbUV(uv + vec2(dir * tear * .44, 0.))).rgb;
        // Alternate opaque voids and razor-thin emissive edges. Reassemble
        // the pieces in a different order with each snare.
        float run = lengthX * (13. + 24. * salt) + t * (z + .34);
        float data = hash12(vec2(floor(run), line + floor(sseed.x * 17.)));
        float bits = smoothstep(.46, .74, data) * smoothstep(.54, .62, fract(run));
        float space = smoothstep(.24, .45, abs(lane));
        float front = cut * mask * (.22 + .78 * body);
        float bevel = bell(lane + .24, .041 + 16. / res.y);
        float broken = bell(lane - .10, .086 + 12. / res.y) * bits;
        vec3 lip = glintColour(foil);
        vec3 shards = front * (foil * (.18 * (1. - space) + .66 * broken) + lip * .68 * bevel);
        float pin = bell(lengthX - .006, .004 + .011 * v.z) * bell(lane, .21);
        shards += lip * cut * pin * (.42 + 1.9 * v.z);
        float gap = 1. - .82 * front - .16 * space;
        vec3 behind = (c * (.46 + .74 * wire) + .41 * split) * (.88 + .12 * scan);
        vec2 shift = vec2((.17 + .09 * motif.y) * dir * z, (salt - .5) * .16);
        vec3 reflection = texture(prevTex, fbUV(uv + shift)).rgb;
        // A narrow exposure runs along the moving shutter on the snare.
        // Between hits the slats form a coherent illuminated surface.
        float scanX = dx - 1.9 * ages2.x / tscale();
        float sweep = bell(scanX, .041 + .12 * salt) * mask;
        float roll = smoothstep(-.44, .36, lane);
        float face = mask * (1. - space) * (.071 + .24 * roll * roll);
        vec3 composite = behind * gap + shards * attackLight;
        composite += foil * (face * (.26 + v.x) + .31 * sweep) * body;
        composite += lip * bevel * sweep * (.51 + .8 * v.x);
        composite *= 1. - .82 * bell(joint + .052, .047);
        composite = mix(composite, reflection * .93 + foil * (.07 + .45 * readout), bevelZone);
        float beam = .36 + .64 * readout + lock * (.79 + melody.w) + .6 * ricochet;
        return composite + tracer * edgeLight * beam * (1. - .62 * space);
    }
    c += foil * bell(lengthX, .041) * attackLight * cut * .52;
    return c;
}

vec3 glitchField(vec2 uv, bool fine) {
    // Send the slices down a twisting corridor. The apparent width of
    // a scanline follows its distance from the eye, even in reverse.
    float pos = .92 * travel.x;
    vec2 p = plane(uv);
    vec2 focus = vec2(.14 * sin(.71 * pos) + .085 * fx.x, .1 * cos(.58 * pos));
    vec3 c = vec3(0.);
    for (int j = 3; j > 0; --j) {
        float layer = floor(pos) + float(j);
        float z = .94 * (layer - pos);
        vec2 q = (p - focus) * z;
        q = spin2(.11 * sin(.89 * layer) + .084 * travel.w + .27 * motif.z) * q;
        q.x += .34 * cos(2.7 * layer + fx.z * 6.28);
        float fade = smoothstep(.12, .57, z) * (1. - smoothstep(1.48, 2.81, z));
        fade *= 1. - smoothstep(.39, .78, abs(q.y));
        vec3 slice = glitchSlice(uv, q, layer, fine);
        c = mix(c, max(c * .59, slice), fade);
    }
    if (fine) return c;
    vec2 smear = vec2(.37 * sin(floor(p.y * 23.) + drift.x) + .5 * snapLight(), .12 * cos(4. * p.x + drift.z));
    vec2 back = uv - min(tm.y, .044) * (smear + (p - focus) * travel.y) / vec2(aspect(), 1.);
    return max(c * .54, echoAt(back, 7.9 + 3.8 * (1. - arrange.x)));
}
