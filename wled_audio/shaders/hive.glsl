// A field of backlit, motorised hexagons. Each cap has its own travel,
// from a recessed dark tile to a lit prism with three visible side faces.
float honeyDist(vec2 p) {
    p = abs(p);
    return max(p.x, dot(p, vec2(0.5, 0.8660254)));
}
vec2 honeyCentre(vec2 p) {
    const vec2 stride = vec2(1.0, 1.7320508);
    vec2 a = (floor(p / stride + 0.5)) * stride;
    vec2 b = (floor(p / stride) + 0.5) * stride;
    return dot(p - a, p - a) < dot(p - b, p - b) ? a : b;
}
vec2 honeySpace(vec2 uv) {
    vec2 p = (uv - vec2(0.5, 0.46)) * vec2(aspect(), 1.0);
    float rot = 0.18 * sin(barPhase() * 0.125 + fx.z * 6.28);
    // A pitched camera moves in a little as the panels close on a build.
    p = mat2(cos(rot), -sin(rot), sin(rot), cos(rot)) * p;
    p.y = (p.y - 0.043) * 1.56;
    return p * (6.2 - 1.18 * song.z - 0.36 * cue.x) / max(0.45, 1.0 - p.y * 0.57);
}
// x is the cap lift, y the wave, z the spectrum and w the LED position.
vec4 honeyActuator(vec2 id) {
    float ph = barPhase();
    float r = length(id);
    float a = atan(id.y, id.x + 0.00001);
    float index = abs(fract(a / (2.0 * PI) + 0.5) * 2.0 - 1.0);
    float band = bandAt(index);
    float crown = pow(0.5 + 0.5 * cos(a * 3.0 - 0.78 * r + 0.5 * ph), 3.0);
    float wave = bell(r - ages.x * 17.0 / tscale(), 1.24) * rhythm.y;
    float pulse = bell(r - ages2.z * 9.0 / tscale(), 0.98);
    float tide = 0.5 + 0.5 * sin(r * 1.12 - 0.5 * ph);
    float gather = bell(r - (1.0 - song.z) * 7.5, 1.25) * song.z;
    float flash = (0.50 * pulse + 0.91 * wave + gather + cue.x * bell(r, 5.0)) * music();
    // Kick raises the central pistons. A snare catches alternating
    // diagonals while new notes lift the petals of the rotating crown.
    float pair = 0.5 + 0.5 * cos(id.x * PI + id.y * 1.814 + ph * 0.5);
    flash += 0.39 * thump() * bell(r, 4.3) + 0.29 * pair * snapLight()
           + 0.41 * note() * crown + 0.10 * strike() * (1.0 - pair);
    float lift = clamp(0.04 + 0.25 * tide + 0.42 * crown * (0.55 + level())
                     + 0.19 * band + 0.44 * flash - 0.15 * song.z, 0.04, 0.96);
    float bank = mod(round(id.x * 2.0), 3.0);
    float seek = 0.5 + 0.5 * cos(ph * 0.5 - bank * 2.0944);
    lift *= 0.36 + 0.44 * seek + 0.20 * hash12(id + 17.0);
    // Soft passages keep a low, gently undulating surface. The travelling
    // crown and the downbeat no longer throw full-height pistons in a rest.
    lift = mix(0.19, lift, keyCol.a);
    return vec4(lift, mix(0.14, flash + 0.3 * crown, keyCol.a), band, index);
}
vec3 honeyTint(vec4 m, vec2 id) {
    float r = length(id);
    vec3 band = histAt(m.w, min(3.9, r * 0.25 * tscale()));
    vec3 shade = mix(fillCol.rgb, keyCol.rgb, 0.50 + 0.50 * sin(r * 1.25 - barPhase() * 0.25));
    vec3 tint = mix(shade, accCol.rgb, smoothstep(0.2, 1.25, m.y));
    return lamp(band, tint) + music() * tint * (0.095 + 0.24 * m.z + 0.11 * m.y);
}
vec3 honeyLight(vec2 uv) {
    vec2 p = honeySpace(uv) - vec2(0.0, 0.53);
    vec2 id = honeyCentre(p);
    vec4 m = honeyActuator(id);
    vec2 q = p - id;
    q.y -= 1.60 * m.x - 0.53;
    float edge = honeyDist(q);
    float light = (0.024 + 0.09 * m.y) * bell(edge - 0.42, 0.19);
    return honeyTint(m, id) * light + accCol.rgb * music() * 0.008 * m.y;
}

vec3 honeySharp(vec2 uv, vec3 base) {
    vec2 p = honeySpace(uv);
    float aa = max(0.004, 8.0 / res.y);
    // Trace the staggered rows from front to back. At most four rows
    // can intersect this ray even with the pistons fully extended.
    float front = ceil((p.y - 1.60 - 0.56) / 0.8660254);
    vec3 c = base * 0.34;
    float through = 1.0;
    for (int k = 0; k < 4; k++) {
        float row = front + float(k);
        float stagger = 0.5 * mod(row, 2.0);
        vec2 id = vec2(floor(p.x - stagger + 0.5) + stagger, row * 0.8660254);
        if (abs(p.x - id.x) > 0.49 || p.y - id.y < -0.56) continue;
        vec4 m = honeyActuator(id);
        float h = m.x * 1.60;
        vec2 local = p - id;
        float prism = honeyDist(local - vec2(0.0, clamp(local.y, 0.0, h)));
        if (prism > 0.48 + aa) continue;
        vec2 q = local - vec2(0.0, h);
        float d = honeyDist(q);
        vec3 col = honeyTint(m, id);
        float bright = 0.27 + m.x * 0.48 + 0.39 * m.y;
        vec3 hotEdge = mix(col, vec3(1.0), music() * min(0.45, 0.02 + 0.16 * m.y));
        // Vertical walls are lit from under the cap, with a bright lip.
        float side = (0.29 + 0.20 * sign(q.x)) * exp(-2.7 * max(0.0, d - 0.44));
        vec3 casing = col * side * (0.24 + 0.69 * m.y) * (0.84 + 0.16 * sin(d * 50.0));
        float bar = bell(d - 0.53, aa + 0.018) + 0.34 * bell(d - 0.62, aa + 0.015);
        casing += hotEdge * (bell(q.x, aa + 0.01) * 0.12 + 0.15 * bell(prism - 0.44, aa + 0.009) + 0.69 * bar);
        // Concentric bevels and a narrow highlight moving across the glass.
        float sweep = dot(p, vec2(0.081, 0.063)) + 0.25 * m.x;
        float gloss = bell(fract(sweep - rhythm.x * 0.25) - 0.5, 0.042);
        float tick = bell(d - 0.235 - 0.068 * m.z, aa + 0.006);
        float facet = cos(floor(0.5 + atan(q.y, q.x + 0.0001) * 3.0 / PI) * PI / 3.0 + barPhase() * 0.5);
        float inset = bell(d - 0.405, aa + 0.012);
        float lit = smoothstep(0.26, 0.88, m.x);
        vec3 cap = col * (0.05 + 0.31 * lit + 0.18 * gloss + 0.14 * m.y) * (0.80 + 0.50 * facet);
        cap += hotEdge * (inset * (0.37 + 0.92 * m.x + 0.64 * m.y) + tick * (0.042 + 0.37 * m.y + 0.12 * hatEnv()));
        cap += col * bell(d, 0.15) * (0.06 + 0.39 * m.y);
        vec3 tile = mix(cap, casing, smoothstep(0.434 - aa, 0.434 + aa, d));
        float coverage = 1.0 - smoothstep(0.455 - aa, 0.455 + aa, prism);
        c += tile * bright * through * coverage;
        through *= 1.0 - coverage;
        if (through < 0.002) break;
    }
    return (c + 0.56 * base) / (1.0 + 0.43 * luma(c));
}
