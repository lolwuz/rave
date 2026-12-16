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

// Kinetic curtain. Three rows of winches suspend glass lamps above a
// reflecting pool. Work in screen heights, with the water at height zero.
const float SILK_WATER = 0.21;

// The motors follow the bar. Slower waves cross the room, then the
// three banks gather into a chevron and pull apart into high arches.
float silkWinch(float x, float z, float seed, float band, float open) {
    float ph = barPhase();
    float side = abs(x);
    float turn = ph * 0.25 + 6.28 * fx.z;
    float wave = sin(5.2 * x - turn + 4.6 * z + 0.34 * sin(turn * 2.0));
    float arch = cos(5.8 * side - 2.3 * z + 1.45 * cos(turn));
    float weave = smoothstep(-0.67, 0.67, sin(ph * 0.125 + 6.28 * fx.z));
    float shape = mix(wave, arch, weave);
    float fold = sin(10.2 * x + 0.5 * ph + 5.3 * z + 0.18 * seed);
    float y = 0.235 + z * 0.24 + (0.123 + 0.061 * z) * shape + 0.044 * fold;
    // The front bank lifts into a proscenium. A second, inverted
    // curve reaches for the water through the opening.
    float crown = cos(side * PI);
    float high = 0.33 + 0.17 * z + (z - 0.43) * 0.35 * crown
               + 0.111 * sin(side * 9.0 - 0.5 * ph + z * 4.4);
    y = mix(y, high, open * (0.67 + 0.32 * cos(turn * 0.5)));
    float gathered = 0.15 + 0.38 * side + 0.105 * z + 0.05 * cos(13.0 * side - ph);
    y = mix(y, gathered, 0.89 * song.z);
    float lift = 0.058 * (0.54 - band) + 0.013 * sin(ph * 0.5 + 17.0 * seed);
    float tug = 0.022 * thump() * (1.0 - side) - 0.019 * snapLight() * side;
    return clamp(y + lift - tug + 0.061 * cue.x * (2.0 * z - 1.0), 0.045, 0.69);
}

// A fluted glass capsule, an opaque collar and a bright bead at the
// bottom. Keep the colour in the edges when the centre goes white.
vec3 silkGlass(vec2 q, float aa, vec3 dye, vec3 spark, float light) {
    float d = length(vec2(q.x, q.y - clamp(q.y, 0.0, 2.7)));
    float glass = 1.0 - smoothstep(1.0 - aa, 1.0 + aa, d);
    float rim = bell(d - 0.85, 0.10 + aa);
    float core = bell(q.x, 0.21 + aa);
    float glint = bell(q.x + 0.55, 0.10 + aa) * bell(q.y - 1.78, 1.34);
    float bead = bell(length(q - vec2(-0.08, 0.04)), 0.46 + aa);
    float neck = bell(q.y - 3.92, 0.18 + aa) * (1.0 - smoothstep(0.52, 0.72 + aa, abs(q.x)));
    vec3 c = dye * (0.35 + rim + 0.68 * core) + spark * (glint + 1.52 * bead);
    return c * glass * light + neck * (0.65 * dye + 0.28 * spark);
}

vec3 silkBank(vec2 p, float z, bool fine, float open, vec3 truss) {
    float ph = barPhase();
    float pitch = 0.020 + 0.042 * z * z;
    float drift = 0.055 * (z + 0.25) * sin(ph * 0.125 + 1.7 * z + fx.z * 6.28);
    // A very small pendulum swing at the bottom of each taut cable.
    float sway = (0.83 - p.y) * (0.013 * sin(ph * 0.5 + 2.8 * p.x + 4.0 * z) + fx.x * 0.041);
    float slot = (p.x + drift + sway) / pitch + z * 0.71;
    float i = floor(slot);
    float dx = (fract(slot) - 0.5) * pitch;
    float x = 2.0 * (i + 0.5 - z * 0.71) * pitch / aspect();
    float index = clamp(0.5 + 0.5 * x, 0.0, 1.0);
    float side = min(1.0, abs(x));
    float seed = hash12(vec2(i, z + 3.82));
    float band = mix(bandAt(side), peakAt(side), 0.45);
    float y = silkWinch(x, z, seed, band, open);
    float dy = p.y - y;
    float radius = pitch * (0.166 + 0.040 * seed) * (1.0 + 0.11 * thump());
    float along = clamp((0.82 - p.y) / (0.82 - y), 0.0, 1.0);
    float cable = smoothstep(3.55 * radius, 4.1 * radius, dy);
    float lane = 0.5 + 0.5 * cos(i * PI + 2.0 * ph + z * PI);
    float chase = 0.5 + 0.5 * cos(11.0 * side - ph + 5.0 * z);
    float burst = bell(side - 1.56 * ages.x / tscale(), 0.145) * rhythm.y;
    float front = bell(side - 1.02 * ages2.z / tscale(), 0.16);
    // Light descends through the cable in two beats. On the answer
    // a second packet climbs the alternating strands from the lens.
    float travel = bpos() * 0.5 + 0.17 * z - 0.28 * side;
    float packet = bell(fract(travel - along * 0.78 + 0.5) - 0.5, 0.068);
    float answer = bell(fract(travel + along * 0.85) - 0.5, 0.039);
    float flash = (0.5 + 0.5 * cue.w) * (strike() + 0.83 * snapLight() * lane);
    float fuel = 0.42 + 0.38 * level() + 0.18 * song.z + 0.34 * cue.x;
    float lampPower = (0.51 + 0.53 * chase + 0.40 * band + 0.76 * thump()
                     + 0.95 * flash + 0.77 * burst + 0.72 * note() * (1.0 - lane)) * fuel;
    float tint = 0.5 + 0.5 * sin(x * 4.8 + z * 3.8 - ph * 0.25);
    vec3 hue = mix(keyCol.rgb, fillCol.rgb, tint);
    vec3 signal = histAt(index, along * tscale() * (0.82 + 0.34 * z));
    vec3 dye = lamp(signal + 0.4 * truss, hue) + hue * music() * (0.36 + 0.24 * z);
    vec3 spark = mix(accCol.rgb, vec3(1.0), 0.30 + 0.22 * flash) * music();
    float bank = 0.54 + 0.46 * z;
    float flow = packet * (0.54 + 0.82 * note()) + answer * (0.16 + 0.84 * snapLight() + song.z) * lane;
    if (!fine) {
        // Shafts in mist, including the beam below each pendant and
        // the coloured ellipse it casts on the surface of the pool.
        float shaft = bell(dx, pitch * 0.25);
        float cone = max(0.0, -dy);
        float beam = bell(dx, 0.68 * radius + cone * 0.032);
        float wash = (0.022 + 0.080 * chase + 0.12 * flow + 0.043 * burst) * cable;
        float pool = bell(p.y, 0.017 + 0.021 * y) * (0.18 + 0.42 * thump() + 0.44 * front);
        float water = (0.036 + 0.075 * open + 0.13 * note() + 0.11 * burst)
                    * smoothstep(0.0, radius, cone) * exp(-cone * 4.2);
        float aura = bell(dy - radius, 0.038 + 2.35 * radius) * (0.19 + 0.66 * shaft);
        return dye * bank * (wash * shaft + lampPower * (aura + beam * (water + pool)));
    }
    float px = 0.81 / res.y;
    float width = pitch * 0.038;
    float fibre = bell(dx, width + px) * (width + 0.0008) / (width + px);
    float beads = bell(fract((dy - 4.0 * radius) / (0.018 + 0.012 * z)) - 0.5, 0.17 + px / pitch);
    float dimmer = 0.23 + 0.49 * chase + 0.28 * band + 0.58 * burst + 0.56 * front + 0.31 * thump();
    vec3 c = dye * dimmer * (0.34 + 0.83 * beads) * fuel;
    c += (1.4 * dye + 0.48 * spark) * flow + spark * beads * flash * (0.17 + 0.66 * chase);
    c *= fibre * cable;
    if (abs(dy) < 5.0 * radius + px) {
        c += silkGlass(vec2(dx, dy) / radius, px / radius, dye, spark, lampPower * 1.72);
    }
    // A backbeat releases beads of light from the pendants. Vary the
    // release times so the lowest ones reach the water in a ripple.
    float fall = max(0.0, ages2.x / tscale() - seed * 0.14);
    float gap = -dy - fall * fall * 1.23;
    float tail = bell(gap, 0.003 + min(0.07, fall * 0.12)) * step(gap, 0.0);
    float drop = bell(gap, 0.0035 + px) + 0.31 * tail;
    c += (spark + dye) * drop * smoothstep(0.35, 0.89, seed) * smoothstep(0.0, 0.032, -dy)
       * bell(dx, 0.27 * radius + px) * (0.63 + 0.84 * open);
    return c * bank;
}

vec3 silkCurtain(vec2 uv, bool fine) {
    vec2 p = vec2((uv.x - 0.5) * aspect(), uv.y - SILK_WATER);
    float reflectionGain = 1.0;
    float open = smoothstep(0.47, 0.94, level() + 0.14 * song.y + 0.38 * cue.x);
    vec3 surface = vec3(0.0);
    if (p.y < 0.0) {
        float depth = -p.y / SILK_WATER;
        vec2 water = vec2(p.x * 19.0, depth * 92.0 - tm.x * 0.91);
        float grain = vnoise(water) - 0.5;
        float chop = vnoise(water * 2.7 + tm.x * 0.54) - 0.5;
        float rip = length(vec2(p.x, 1.7 * p.y)) - 1.84 * ages.x / tscale();
        float ring = bell(rip, 0.067) * rhythm.y;
        p.x += (grain + 0.53 * chop) * (0.009 + 0.045 * depth + 0.043 * ring);
        p.y = depth * (0.69 + 0.056 * grain + 0.055 * chop + 0.027 * ring);
        reflectionGain = (0.62 - 0.31 * depth) * (0.78 + 1.2 * chop);
        surface = music() * mix(fillCol.rgb, accCol.rgb, depth) * ring * (0.25 + chop) * 0.24;
    }
    vec3 truss = ledTop(uv.x);
    vec3 foot = lamp(led(uv.x), keyCol.rgb);
    vec3 c = vec3(0.0);
    int banks = upTo(3);
    for (int j = 0; j < banks; ++j) {
        c += silkBank(p, 0.5 * float(j), fine, open, truss);
    }
    if (!fine) {
        float air = fbm(p * vec2(3.9, 6.2) + vec2(0.064, -0.18) * tm.x);
        c *= 0.32 + 1.54 * air * air;
        c += foot * air * bell(p.y, 0.133) * (0.26 + 0.44 * thump());
        c += mix(keyCol.rgb, fillCol.rgb, uv.x) * music() * air * air
           * (0.075 + 0.066 * note()) * bell(p.y - 0.24, 0.24);
    } else {
        float pixel = bell(fract(uv.x * clamp(nLeds(), 52.0, 112.0)) - 0.5, 0.22);
        float pass = bell(abs(p.x) - ages2.z * 1.45 / tscale(), 0.14);
        c += foot * (0.48 + 1.73 * pixel + 1.2 * pass + thump()) * bell(p.y - 0.007, 0.0043);
        c += dust(uv, foot + truss) * 0.60;
    }
    return max(vec3(0.0), c * reflectionGain + surface);
}
