// Two pools of light turn opposite corners of the room on each beat.
// The same coordinate runs around the ceiling, sides and floor.
// Keep the tiles, wall pattern clock and flat game surface independent.
vec2 panelChase(vec2 edge, bool flank, float travel, float room) {
    float along = flank ? edge.y * sign(edge.x) : -edge.x * sign(edge.y);
    float side = (flank ? .5 : 1.5) + .5 * along;
    float lag = travel * (.83 + 1.42 * song.z);
    // Round each corner briskly on the beat, then coast along the wall.
    // The speed joins smoothly when the phase wraps.
    float swing = tm.z + .109 * room * sin(2. * PI * tm.z);
    float d = side - (mod(beat.x, 2.) + swing) + lag;
    float front = mod(d + 1., 2.) - 1.;
    float reply = abs(front) - 1.;
    float open = smoothstep(.56, .93, level()) * room;
    float head = bell(front, .097) + open * bell(reply, .11);
    float tail = bell(front + .14, .21) + open * bell(reply, .21);
    return vec2(head, tail) * cue.z * (.28 + .72 * level());
}

// The light wall folds out into a room. Project a ray onto the back wall,
// side walls, floor or ceiling and keep one continuous coordinate system
// for all 16 patterns. During the pad game the surface stays completely flat.
vec3 panelRoom(vec2 uv, bool fine) {
    float game = wallfx3.w;
    // A vocal can still fill the level meter after the rhythm section
    // drops out. Use the loss of registers relative to this song, and
    // open the room immediately on the first returning bass note.
    float liveRoom = rhythm.w * (1. - game);
    float release = max(cue.x, arrange.y);
    float body = smoothstep(.48, .96, arrange.x);
    float room = mix(1., max(body * body, max(release, .34 * song.z)), liveRoom);
    float ph = barPhase();
    vec2 p = (uv - 0.5) * 2.0;
    float span = 0.635 + room * motionRate() * (0.047 * sin(ph * 0.125) + 0.035 * thump()) - 0.24 * song.z + 0.14 * cue.x;
    span += liveRoom * (.096 * (release - cue.x) + .037 * room * kickEnv() * motionRate());
    vec2 ctr = vec2(0.06 * sin(ph * 0.25) + fx.x * 0.1, 0.035 * cos(ph * 0.125)) * (1.0 - song.z);
    ctr *= .18 + .82 * room;
    vec2 ray = p - ctr * (1.0 - game);
    vec2 size = mix(vec2(span, span * 0.95), vec2(1.0), game);
    vec2 hit = abs(ray) / size;
    float depth = max(hit.x, hit.y);
    float z = 1.0 / max(depth, 1.0);
    float travel = 1.0 - z;
    vec2 at = ray * z / size;
    bool flank = hit.x > hit.y;
    vec2 chase = panelChase(at, flank, travel, room) * music() * (1. - game);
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
    // Twelve fixture banks spell the chord. Players occupy separate
    // columns, yielding the middle of the back wall to the lead.
    vec4 part = playing();
    float lane = 12. * cell.x / cols;
    float seat = dot(part, exp(-.72 * pow(abs(lane - vec4(2., 4.5, 7.5, 10.)), vec4(2.))));
    seat += backingParts.x * bell(lane-6., 1.) + lowPart() * bell(at.y+.82, .13) + drumPart() * bell(orbit-.89, .11);
    float beam = bell(at.x - .42 * spot.z - .39 * spot.y, .16 + .28 * abs(at.y));
    tiles *= 1. - .31 * spot.x * (1.-beam);
    tiles += energy * (.22 * hue * seat * (.48+.52*cos(cell.y * .57 - ph))
             + accCol.rgb * (.14 * chordTone(lane) * bell(at.y-.33*voicing.z, .35)
             + (.44 * spot.x + .16 * spot.w) * beam));
    float diagonalBank = bell(abs(at.y) - orbit, 0.105);
    // The kick moves the frame. The snare lights a diamond of tiles
    // that runs out from the centre along the four diagonals.
    float snare = bell(orbit + abs(at.y) - .28 - 5.2 * ages2.x / tscale(), .18);
    float columns = 0.5 + 0.5 * cos(cell.x * 0.79 - ph);
    tiles += energy * accCol.rgb * (0.24 * diagonalBank * snapLight() + 0.13 * note() * sweep
                                    + 0.062 * strike() * columns * columns
                                    + snare * snareEnv() * (.21 + .43 * diagonalBank));
    // The light catches the outer rows of the back wall, then runs up
    // the side panels. During a build it gathers against the far frame.
    float apronLight = smoothstep(.55, 1., depth) * (1. - smoothstep(.06, .38, travel) * song.z);
    tiles *= 1. + apronLight * (.84 * chase.y + .69 * chase.x);
    tiles += apronLight * (.39 * chase.x * accCol.rgb + .22 * chase.y * hue);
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
    float frame = fineLine(depth - 1.0, 0.009, 1.3 / res.y);
    float strip = bell(abs(hit.x - hit.y) * z, 0.012);
    float slit = bell(ring - 0.5, 0.044 + 0.023 * song.z);
    float diagonal = 0.5 + 0.5 * sin(ph + 28.0 * travel + sign(p.x * p.y) * PI * 0.5);
    float rails = strip * (0.27 + diagonal + snareEnv()) + slit * (0.07 + 0.38 * flight + 0.24 * song.z);
    vec3 edge = mix(hue, accCol.rgb, 0.55 + 0.35 * flight);
    vec3 lamps = edge * (rails * smoothstep(0.0, 0.025, x)
                      + frame * (0.44 + 0.34 * crest + 0.55 * cue.x));
    // Leave the central strip and a small moving point on the frame.
    // The corner chase spreads onto the ceiling and floor as the
    // accompaniment fills out again.
    float stripLight = .060 + .22 * bell(at.y, .11);
    tiles *= mix(stripLight, 1., room);
    lamps *= .15 + .85 * room;
    lamps += (edge + .46 * accCol.rgb) * chase.x * (frame * (.26 + 2.14 * room) + slit * .82 * room);
    float apron = 1.0 - smoothstep(0.0, 0.035, abs(depth - 1.0));
    tiles *= 1.0 - (1.0 - game) * 0.83 * apron;
    return tiles + lamps * energy * (0.65 + 0.58 * level());
}

// Glitch. Horizontal slices of the live waveform shear and smear in
// different directions. Pitch memory sets the length of each tear.
vec3 glitchSlice(vec2 uv, vec2 p, float layer, bool fine) {
    vec4 flow = backingDrift();
    float t = stageTime();
    float backing = stageMotion();
    float body = mix(1., arrange.x, music());
    float tear = .008 + (.18 * snapLight() + .082 * note() + .14 * arrange.z) * backing;
    float y = p.y + .039 * sin(3. * p.x + .71 * flow.x) * (.32 + song.z);
    float row = (y + .023 * sin(.65 * t)) * 37.;
    float line = floor(row);
    float salt = hash12(vec2(line, fx.z * 101. + layer));
    // Sample-and-hold: each strip reads a different moment of the
    // melody. A sparse passage locks the strips back into one signal.
    float history = clamp(abs(line) * .052, .0, 1.5);
    float signal = leadAt(history);
    float lock = bell(y - .27 * signal, .062 + .064 * melody.y);
    float ricochet = bell(abs(y) + .47 * log(max(.001, arrange.y)), .073);
    // Interleaved groups of four slats cut in opposite directions.
    // Hold each edit, then close the last few rows just in time for
    // the next beat. A snare breaks the straight cut into finer teeth.
    float bank = floor(line / 4.);
    float side = 2. * mod(bank, 2.) - 1.;
    float delay = .11 * fract(line * .25);
    float turn = smoothstep(.69 + delay, 1., tm.z);
    float stop = (2. * mod(beat.x, 2.) - 1.) * (1. - 2. * turn);
    float grid = cue.z * music() * backing;
    float splice = side * stop * grid * motionRate();
    float cutIn = smoothstep(.14, .96, arrange.w) * (1. - arrange.y);
    float release = arrange.y * (1. - smoothstep(.70, 1., arrange.y));
    float lo = floor(y * 13. + .53 * sin(t * .44));
    float speed = sin(8. * lo + .84 * t + layer) + fx.x;
    float offset = .087 * speed * body + .12 * sin(y * 6. + t) + tear * (salt - .5) * 2.;
    offset += .38 * signal + .23 * ricochet * (salt - .5);
    float ridge = .25 * sin(4. * y + flow.y) + .091 * cos(12. * y + .81 * t);
    offset += splice * (.113 + .115 * aim.w + .091 * salt * snareEnv());
    // A kick punches alternating slats out of line, even off the grid.
    // With no backing, join the cuts around the held melody.
    offset += side * .107 * kickEnv() * backing * music() * motionRate();
    offset = mix(.84 * ridge + .16 * signal, offset, .06 + .94 * backing);
    offset += side * (.24 + .38 * salt) * release;
    // Splice the waveform back together before the bass throws the
    // two tracks apart. Keep the lead visible down the centre.
    offset = mix(offset, ridge + .16 * signal, .93 * cutIn);
    // Interleaved tracks shear in opposite directions, then splice
    // back together around the solo waveform.
    vec4 part = playing();
    float track = dot(part, vec4(side, sign(salt-.5), sin(y*7.), cos(y*18.)));
    offset += .093 * track + .074 * backingParts.x * speed + .058 * side * rootTurn();
    ridge += .083 * voicing.z + .052 * voicing.w * side;
    offset = mix(offset, ridge + .16*spot.z - .23*spot.y, .7*spot.x);
    float x = p.x + offset;
    float freq = .5 + .5 * sin(y * 8. + .17 * flow.y + .7 * salt);
    float amp = mix(spectrumAt(freq, .2 + .98 * abs(x)), bandAt(freq), .48);
    float width = .11 + .09 * body + amp * .58 + thump() * .16;
    width *= (.58 + .42 * backing) * (1. - .48 * cutIn);
    float u = (x - ridge) / width;
    float presence = bell(u, .61);
    float freqLine = .5 + .5 * sin((x - ridge) * (34. + 13. * salt) + 32. * amp);
    float ink = traces(clamp(.5 + .49 * u, 0., 1.)).y;
    float paint = bell(u - .38 * ink, .062 + .13 * salt) + (.062 + .32 * snapLight()) * pow(freqLine, 5.);
    float strength = .16 + .94 * amp + .46 * note() + .63 * snapLight();
    strength += .34 * chordTone(line) + .41 * spot.x + .27 * drumPart() * salt;
    strength += .26 * lowPart() * bell(y, .33);
    vec3 tint = dye(.4 + .33 * speed + .32 * amp + .16 * salt + .11 * layer);
    vec3 c = tint * strength * presence * (.045 + paint);
    // A streak of sound fractures into thin slivers of different depths.
    // Stagger the track speeds so the cuts shear past one another, even
    // while the centre of the waveform stands still.
    float lane = fract(row) - .5;
    float z = hash12(vec2(line * .47, fx.z * 31.7));
    float dir = 2. * step(.5, hash12(vec2(bank, .64))) - 1.;
    float band = abs(fract((line + 24.) / 48.) * 2. - 1.);
    vec3 v = voice(band);
    float splitX = dir * (p.x + .26 * offset - .44 * ridge + .126 * splice * (1. - cutIn)) / (.69 + .65 * z);
    float dx = splitX - .11 * sin(1.7 * t + bank);
    float endX = .11 + .59 * v.x + .16 * salt + .11 * snapLight();
    endX *= (.14 + .86 * backing) * (1. - .82 * cutIn) * (1. + .24 * splice + .58 * release);
    float lengthX = endX - dx;
    float mask = smoothstep(-.06, .105, dx) * smoothstep(-.002, .003, lengthX);
    float cut = smoothstep(.16, .43, z);
    float attackLight = .23 + .63 * v.z + .45 * snapLight() + .22 * note() + .31 * ricochet;
    vec3 foil = dye(.37 * z + .59 * band + .067 * flow.y);
    // A diagonal break in the data catches passing tones. Its upper
    // face mirrors the preceding layer, its lower lip casts a shadow.
    float joint = x - ridge + .16 * sin(y * 7. + motif.x * 6.28);
    float size = .016 + .04 * z + .08 * lock;
    float edgeLight = bell(joint, .004 + .94 / res.y);
    float bevelZone = smoothstep(-.006, .004, joint) * (1. - smoothstep(.7 * size, size, joint));
    float readout = .5 + .5 * cos(13. * y + flow.y + 3. * signal);
    vec3 tracer = glintColour(foil);
    c *= .29 + .71 * body;
    c += tracer * bell(joint, .028) * (.17 + .57 * lock + .4 * ricochet);
    if (fine) {
        float wire = fineLine(lane, .052, 21. / res.y);
        float scan = .55 + .45 * sin(uv.y * res.y * 2.1);
        vec3 split = texture(prevTex, fbUV(uv + vec2(dir * tear * .44, 0.))).rgb;
        // Alternate opaque voids and razor-thin emissive edges. Reassemble
        // the pieces in a different order with each snare.
        float run = lengthX * (13. + 24. * salt) + t * (z + .34);
        float data = hash12(vec2(floor(run), line + floor(sseed.x * 17.)));
        float bits = smoothstep(.46, .74, data) * smoothstep(.54, .62, fract(run));
        float space = smoothstep(.24, .45, abs(lane));
        float front = cut * mask * (.22 + .78 * body);
        float bevel = fineLine(lane + .24, .041, 16. / res.y);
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
        float sweep = bell(scanX, .041 + .12 * salt) * mask * backing;
        float roll = smoothstep(-.44, .36, lane);
        float face = mask * (1. - space) * (.071 + .24 * roll * roll);
        vec3 composite = behind * gap + shards * attackLight;
        composite += foil * (face * (.26 + v.x) + .31 * sweep) * body;
        composite += lip * bevel * sweep * (.51 + .8 * v.x);
        composite *= 1. - .82 * bell(joint + .052, .047);
        composite = mix(composite, reflection * .93 + foil * (.07 + .45 * readout), bevelZone);
        float beam = .36 + .64 * readout + lock * (.79 + melody.w) + .6 * ricochet;
        composite *= 1. + .43 * splice * (1. - cutIn);
        beam += (.74 + .44 * salt) * grid * (1. - smoothstep(.0, .24, tm.z));
        return composite + tracer * edgeLight * beam * (1. - .62 * space);
    }
    c += foil * bell(lengthX, .041) * attackLight * cut * .52;
    return c;
}

vec3 glitchField(vec2 uv, bool fine) {
    // Send the slices down a twisting corridor. The apparent width of
    // a scanline follows its distance from the eye, even in reverse.
    vec2 motion = stageTravel();
    float pos = .92 * motion.x;
    float backing = stageMotion();
    vec2 p = plane(uv);
    vec2 focus = vec2(.14 * sin(.71 * pos) + .085 * fx.x, .1 * cos(.58 * pos));
    vec3 c = vec3(0.);
    for (int j = 3; j > 0; --j) {
        float layer = floor(pos) + float(j);
        float z = .94 * (layer - pos);
        vec2 q = (p - focus) * z;
        q = spin2(.11 * sin(.89 * layer) + .084 * travel.w + .27 * motif.z) * q;
        // Close each shutter in place. If the camera stops right up
        // against a sheet, let the next, readable trace show through.
        q.x += .34 * cos(2.7 * layer + fx.z * 6.28);
        float fade = smoothstep(.12, .57, z) * (1. - smoothstep(1.48, 2.81, z));
        fade *= mix(smoothstep(.72, 1., z), 1., backing);
        fade *= 1. - smoothstep(.39, .78, abs(q.y));
        vec3 slice = glitchSlice(uv, q, layer, fine);
        c = mix(c, max(c * .59, slice), fade);
    }
    if (fine) return c;
    vec4 flow = backingDrift();
    vec2 smear = vec2(.37 * sin(floor(p.y * 23.) + flow.x) + .5 * snapLight(), .12 * cos(4. * p.x + flow.z));
    vec2 back = uv - min(tm.y, .044) * (backing * smear + (p - focus) * motion.y) / vec2(aspect(), 1.);
    return max(c * .54, echoAt(back, 7.9 + 3.8 * (1. - arrange.x) + 8. * restPath.z));
}
