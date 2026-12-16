// Prism. Seven suspended trusses viewed through a moving camera. Each
// portal, the shafts above it and its reflection share one perspective.
const float PLINTH = 0.208;
const float VANISH = 0.387;
vec2 prismPoint(vec2 uv) {
    vec2 p = vec2((uv.x - 0.5) * aspect(), uv.y);
    if (p.y < PLINTH) {
        float z = PLINTH - p.y;
        float ripple = vnoise(p * vec2(45.0, 330.0) + vec2(0.0, tm.x)) - 0.5;
        p.x += ripple * (0.008 + 0.14 * z);
        p.y = PLINTH + z * (1.72 + 0.54 * ripple);
    }
    return p;
}
float prismFloor(vec2 uv) {
    if (uv.y >= PLINTH) return 1.0;
    float grain = hash12(floor(uv * vec2(180.0, 670.0)));
    return (0.19 + 0.29 * grain) * exp((uv.y - PLINTH) * 6.0);
}
vec2 vanishingPoint() {
    float ph = barPhase() * 0.125 + fx.z * 6.28;
    float drift = (1.0 - song.z) * (0.46 + 0.54 * level());
    return vec2((0.115 * sin(ph) + 0.06 * fx.x) * drift, VANISH + 0.045 * cos(ph) * drift);
}
float portalScale(float i) {
    // The front stays planted as bass pushes the inner frames forward.
    return min(1.0, aspect() * 0.80) / (1.0 + i * (0.36 - 0.063 * thump() + 0.23 * song.z) + 0.055 * i * i);
}
vec2 prismProjection(vec2 p, vec2 vp, float s) {
    // All depth planes converge to vp. The closest frame stays on its marks.
    return p - mix(vp, vec2(0.0, VANISH), s);
}
vec3 prismLight(vec2 uv) {
    vec2 p = prismPoint(uv);
    vec2 vp = vanishingPoint();
    vec2 q = p - vp;
    float a = atan(q.y, q.x);
    float r = length(q);
    float ph = barPhase();
    float fog = fbm(p * vec2(3.0, 5.2) + vec2(0.08, -0.18) * tm.x);
    float rig = smoothstep(0.26, 0.95, level() + 0.17 * song.y + 0.39 * song.z + cue.x);
    vec3 fill = lamp(avg.rgb, fillCol.rgb) + fillCol.rgb * music() * 0.28;
    vec3 key = lamp(led(0.5), keyCol.rgb) + keyCol.rgb * music() * 0.30;
    // Backlit haze, broken into rays by rotating shutters. The centre
    // stays narrow during the build so the reveal has room to spread.
    float spread = 0.065 + (0.36 * rig + 0.28 * note()) * (1.0 - song.z) + 0.22 * cue.x;
    float shafts = pow(0.5 + 0.5 * cos(a * 24.0 + ph * 0.5 + 1.8 * sin(a * 5.0)), 8.0);
    vec3 c = mix(fill, key, smoothstep(-0.2, 0.3, q.y)) * exp(-r * 3.8)
           * (0.16 + spread * shafts * (0.7 + 0.9 * kickEnv()));
    float s = portalScale(0.0);
    float x = abs(p.x);
    float side = sign(p.x);
    float y = p.y - PLINTH;
    // Paired fixtures on the wings split into a fan and fold back to the apex.
    for (int j = 0; j < 6; j++) {
        float fi = float(j) / 5.0;
        float start = min(aspect() * 0.486, 0.56 * s + 0.27 * fi);
        float aim = -0.64 + 0.38 * sin(ph * 0.25 + 3.0 * fi + fx.z * 6.28)
                    + (fi - 0.5) * (1.19 * rig + 0.68 * snareEnv() + 0.24 * note());
        float slope = mix(aim, -start / (VANISH + 0.485 * s - PLINTH), song.z);
        float d = x - start - y * slope;
        float width = 0.003 + y * (0.014 + 0.026 * fi);
        float sweep = 0.50 + 0.50 * cos(2.0 * ph - fi * 4.5);
        float on = (0.30 + sweep * 0.70) * ((j % 2 == 0) ? 0.90 + 0.54 * thump() : rig + 0.72 * strike());
        vec3 lampC = lamp(led(0.50 + side * start / aspect()), mix(fillCol.rgb, accCol.rgb, fi));
        c += lampC * on * (bell(d, width) + 0.15 * bell(d, 3.0 * width))
           * exp(-1.5 * y) * (0.42 + 0.8 * rig + 0.47 * kickEnv() + cue.x);
    }
    c *= (0.26 + 2.3 * fog * fog);
    vec3 sun = mix(accCol.rgb, vec3(1.0), 0.54);
    c += music() * sun * (bell(r, 0.028) + 0.36 * bell(r, 0.093))
         * (0.16 + 0.58 * song.z + 0.72 * cue.x + 0.43 * kickEnv());
    c += ledSoft(uv.x, 0.035) * bell(y, 0.07) * (0.24 + 0.25 * fog);
    return c * prismFloor(uv);
}

vec3 prismSharp(vec2 uv) {
    vec2 p = prismPoint(uv);
    vec2 vp = vanishingPoint();
    float ph = barPhase();
    float aa = max(0.00055, 0.85 / res.y);
    float lift = clamp(0.32 + 0.56 * level() + 0.18 * song.y, 0.0, 1.0);
    vec3 ice = mix(accCol.rgb, vec3(1.0), 0.46);
    vec3 c = vec3(0.0);
    // Each frame has three LED faces, with dark housings and two lines
    // of chasing lights. On a kick the light runs from the back to the front.
    for (int i = 6; i >= 0; --i) {
        float k = float(i);
        float s = portalScale(k);
        vec2 q = prismProjection(p, vp, s);
        // Roll the trusses independently around their suspension points.
        float roll = sin(ph * 0.25 - k * 0.68) * (0.09 + 0.20 * song.z + 0.15 * cue.x) * k / 6.0;
        q = mat2(cos(roll), -sin(roll), sin(roll), cos(roll)) * q;
        float side = sign(q.x);
        q.x = abs(q.x);
        vec2 edge = vec2(0.56, -0.64);
        vec2 v = q - vec2(0.0, 0.485 * s);
        float along = clamp(dot(v, edge) / dot(edge, edge), 0.0, s);
        float diagonal = length(v - edge * along);
        float foot = length(q - vec2(min(q.x, 0.56 * s), -0.155 * s));
        float a = diagonal < foot ? along / s : 1.0 + (1.0 - q.x / (0.56 * s)) * 0.66;
        float d = min(diagonal, foot);
        float width = 0.0085 * s + aa * 0.65;
        float u = a * 0.60;
        float lampX = 0.5 + side * u * 0.5;
        float band = bandAt(clamp(1.0 - u, 0.0, 1.0));
        float front = bell(1.0 - k / 6.0 - ages.x * 2.55 / tscale(), 0.21) * rhythm.y;
        float chase = 0.5 + 0.5 * cos(ph - k * 0.89 - u * 6.28);
        float run = bell(fract(u + k / 7.0 - bpos() * 0.25) - 0.5, 0.12);
        // The build lights the inner frames in sequence, then the whole
        // structure opens outward on the first beat of the drop.
        float build = song.z * bell(k / 6.0 - song.z, 0.27);
        float pulse = 0.80 * front + 0.76 * run + 0.26 * band + 0.93 * cue.x + build;
        pulse += 0.48 * strike() * chase + 0.48 * note() * (1.0 - s) + 0.24 * thump();
        vec3 hue = mix(keyCol.rgb, fillCol.rgb, 0.5 + 0.5 * cos(k * 1.52 + u * PI));
        vec3 col = lamp(led(lampX), hue) + hue * music() * 0.31;
        float cell = abs(fract(a * 42.0) - 0.5);
        float facets = mix(1.0, smoothstep(0.06, 0.16, cell), smoothstep(0.05, 0.24, s));
        float edgeLight = bell(d - width, aa + s * 0.0015);
        float shine = (0.13 + 0.22 * chase + pulse) * (0.25 + 0.75 * s) * lift;
        c *= smoothstep(width, width + aa, d);
        c += col * shine * (0.16 * bell(d, width * 2.3) + 1.35 * facets * bell(d, width * 0.64));
        c += music() * mix(hue, ice, 0.15 + 0.60 * front + 0.20 * run) * edgeLight * shine;
    }
    // Side towers follow the high end of the spectrum. The centre stays
    // clear and the runway below is a perspective projection onto the floor.
    float x = abs(p.x);
    float w = x - 0.57 * portalScale(0.0);
    float h = p.y - PLINTH;
    if (w > 0.0) {
        float lane = w * 18.0;
        float v = fract(floor(lane) * 0.129 + 0.32);
        float panel = 0.1 + 0.4 * w + 0.24 * bandAt(v) + 0.21 * level();
        float dots = smoothstep(0.08, 0.22, abs(fract(h * 73.0) - 0.5));
        float bar = bell(fract(lane) - 0.5, 0.21) * (1.0 - smoothstep(panel, panel + aa, h));
        c += lamp(led(uv.x), fillCol.rgb) * bar * dots * (0.23 + 0.33 * snareEnv() + 0.40 * v);
        c += ice * music() * bell(h - panel, 0.004) * bar * (0.22 + hatEnv());
    }
    c *= prismFloor(uv);
    if (uv.y < PLINTH) {
        float z = 1.0 - uv.y / PLINTH;
        float lane = x / (1.0 + 1.8 * z);
        float flash = bell(z - ages.y * 2.4 / tscale(), 0.21);
        float rail = bell(lane - 0.171, aa + 0.002) + 0.44 * bell(lane - 0.195, aa + 0.0015);
        float path = smoothstep(0.36, 0.48, abs(fract(z * 11.0 / (1.0 + z)) - 0.5));
        c += lamp(led(uv.x), accCol.rgb) * (rail * 0.56 + path * bell(lane - 0.15, 0.055) * 0.28)
           * (0.38 + flash + 0.37 * cue.x);
    }
    return c;
}
