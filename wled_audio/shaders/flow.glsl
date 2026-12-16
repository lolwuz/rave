// Liquid. The soft pass stores three streams of ink, transported by
// the previous frame's currents. The sharp pass lights their surface.
// Coordinates are in picture heights, so vortices stay round in wide windows.
vec2 flowEddy(vec2 p, vec2 origin, float radius, float turn) {
    vec2 d = p - origin;
    float a = turn * exp(-dot(d, d) / (radius * radius));
    return origin + d * cos(a) + vec2(-d.y, d.x) * sin(a);
}
float inkOpening() {
    return smoothstep(0.47, 0.96, level() + 0.16 * song.y + 0.37 * cue.x) * (1.0 - song.z);
}
vec2 inkAxis() {
    float ph = barPhase() * 0.125;
    return vec2(0.056 * sin(ph) + 0.038 * fx.x, 0.039 * cos(ph + fx.z * 6.28));
}
vec2 inkPlane(vec2 uv) {
    return (uv - 0.5) * vec2(aspect(), 1.0) - inkAxis();
}
// A pair of counterrotating currents in a verse, one deep rotating well
// in the chorus. Each build draws both streams together over the centre.
vec2 flowCurrent(vec2 p) {
    float t = tm.x * 0.48 + 6.28 * fx.z;
    float ph = barPhase() * 0.25;
    float open = inkOpening();
    float r = length(p);
    float wave = bell(r - ages.x * 1.78 / tscale(), 0.13) * rhythm.y;
    float tilt = 0.26 * sin(t) + 0.18 * cos(ph) + 0.24 * song.z;
    p = mat2(cos(tilt), sin(tilt), -sin(tilt), cos(tilt)) * p;
    p *= 1.0 - 0.084 * wave - 0.073 * thump() + 0.17 * song.z;
    float stride = mix(0.33 + 0.11 * sin(t * 0.74), 0.15, song.z);
    float lift = 0.13 * cos(ph + t * 0.44);
    float spin = 3.35 + sin(t) + 0.54 * cos(ph) + 0.14 * note();
    p = flowEddy(p, vec2(-stride, lift), 0.30, spin * (1.0 - 0.64 * open));
    p = flowEddy(p, vec2(stride, -lift), 0.31, -spin * (1.0 - 0.66 * open));
    p = flowEddy(p, vec2(0.0), 0.335, open * (5.0 + 1.3 * sin(ph)) + song.z * 1.3);
    p.y += 0.11 * sin(4.4 * p.x + t) + 0.065 * sin(p.x * 10.1 - t + sin(9.4 * p.y));
    p.x += 0.042 * sin(p.y * 14.0 + t + cos(11.0 * p.x - t));
    p.y += 0.016 * sin(21.3 * p.x + p.y * 14.0 - t * 2.3 + sin(p.x * 11.0 + t));
    p.y += 0.0044 * sin(p.x * 55.0 - p.y * 30.0 + t * 2.1 + sin(p.y * 33.0));
    p.y /= 0.78 + 0.25 * level() + 0.18 * audio.x + 0.15 * snapLight() - 0.25 * song.z;
    return p;
}

vec3 fluidLight(vec2 uv) {
    vec2 pos = inkPlane(uv);
    vec2 p = flowCurrent(pos);
    float t = tm.x;
    float r = length(pos);
    // Follow a parcel of ink back to the last frame. Rotate about the
    // core on a high point and push the liquid radially with the drums.
    vec2 n = pos / (r + 0.032);
    vec2 velocity = vec2(-pos.y, pos.x) * (0.44 + 2.19 * inkOpening()) * exp(-2.2 * r * r);
    velocity += vec2(0.18 * cos(6.5 * pos.y + 0.78 * t), 0.16 * sin(6.2 * pos.x + 0.43 * t));
    velocity += n * (0.57 * thump() + 0.65 * cue.x - 0.34 * song.z);
    vec2 back = uv - min(tm.y, 0.05) * velocity / vec2(aspect(), 1.0);
    vec3 dye = texture(prevTex, fbUV(clamp(back, 0.001, 0.999))).rgb;
    float sides = min(min(uv.x, 1.0 - uv.x), min(uv.y, 1.0 - uv.y));
    dye *= smoothstep(0.0, 0.027, sides) * exp(-tm.y * vec3(3.1, 4.7, 7.2));
    float a = 0.128 * sin(4.5 * p.x - 0.72 * t) + 0.044 * sin(18.0 * p.x + t);
    float b = 0.147 * cos(3.7 * p.x + t) + 0.044 * sin(13.0 * p.x - t);
    float fill = 0.56 + 0.28 * fbm(p * vec2(8.5, 11.0) - vec2(t * 0.33, 0.0));
    float u = abs(p.x);
    float kick = rhythm.y * bell(u - ages.x * 1.86 / tscale(), 0.145);
    float snare = bell(abs(p.y) - ages2.x * 1.58 / tscale(), 0.076);
    vec3 jets = vec3(bell(p.y - a, 0.052 + 0.029 * thump()), bell(p.y - b, 0.064 + 0.027 * note()),
                     bell(p.y + 0.4 * a + 0.13 * cos(t - 3.7 * p.x), 0.018 + 0.014 * snapLight()));
    jets *= vec3(0.64 + 0.46 * kick, 0.60 + 0.46 * note(), 0.44 + 0.5 * snapLight());
    jets.z += (snare * 0.37 + 0.46 * kick) * bell(p.y, 0.27);
    return min(vec3(1.0), max(dye, fill * jets));
}

vec3 fluidSharp(vec2 uv, vec3 dye) {
    vec2 pos = inkPlane(uv);
    vec2 p = flowCurrent(pos);
    float r = length(pos);
    float t = tm.x;
    float ink = bell(p.y, 0.32);
    // A height field of ridges, breaking into fine combs on the bright
    // side. Tilt the normal of each ridge to reflect the moving strip.
    float fold = p.y * 5.6 + 0.24 * sin(4.8 * p.x + 2.2 * p.y + t * 0.65)
               + 0.17 * sin(7.5 * p.y - t * 0.86) + 0.12 * (dye.x - dye.y);
    float f = fract(fold);
    float aa = clamp(0.6 * fwidth(fold), 0.0007, 0.46);
    float lip = bell(f - 0.70, 0.022 + aa) * (0.028 / (0.028 + aa));
    float roll = bell(f - 0.58, 0.16);
    float h = sin(6.28 * fold) * 0.013 + 0.057 * (dye.x + dye.y) + 0.019 * dye.z;
    vec3 N = normalize(vec3(-dFdx(h) * res.y, -dFdy(h) * res.y, 1.0));
    vec3 R = reflect(vec3(0.0, 0.0, -1.0), N);
    float u = 0.5 + 0.48 * sin(2.32 * p.x + p.y * 2.5);
    float blend = clamp(0.47 + 0.22 * sin(4.8 * p.x + 1.6 * t) + 0.86 * (dye.g - dye.r), 0.0, 1.0);
    vec3 tint = mix(keyCol.rgb, fillCol.rgb, blend);
    vec3 accent = mix(accCol.rgb, vec3(1.0), 0.28);
    vec3 strip = lamp(ledSoft(0.5 + R.x * 0.48, 0.019), tint);
    vec3 silk = mix(tint, pal(u + 0.19 * R.y), 0.35) * music() + 0.42 * strip;
    float pool = max(dye.x, dye.y) + 0.36 * dye.z;
    vec3 c = silk * (0.014 * ink + 0.29 * pool * pool + ink * (0.045 + 0.12 * roll));
    c += music() * accent * dye.z * dye.z * (0.24 + 0.67 * strike());
    // Reflected strip lights, with fine glints and a softer luminous edge.
    float shine = bell(R.y + 0.27 + 0.29 * R.x + 0.11 * sin(t), 0.12) + 0.52 * bell(R.x - 0.74, 0.072);
    float lines = fold * 10.0 + sin(11.0 * p.x - 0.93 * t) + 0.29 * sin(41.0 * p.y);
    float hair = bell(fract(lines) - 0.5, 0.12) * (1.0 - smoothstep(0.15, 0.55, fwidth(lines)));
    float crest = lip * 1.15 + hair * (0.13 + 0.21 * roll);
    vec3 light = mix(silk, accent * music(), 0.46 + 0.33 * dye.z);
    c += light * (ink * crest + shine * (0.26 * ink + 0.8 * pool)) * (0.63 + 0.55 * note() + 0.29 * level());
    // A bass ripple refracts through the entire sheet, travelling farther
    // on a drop. The thin line and wake follow the same pressure front.
    float wake = bell(r - ages.x * 1.78 / tscale(), 0.052) * rhythm.y + 1.6 * cue.x * bell(r - ages.z * 1.41, 0.09);
    c += light * (0.43 * wake + 0.31 * thump()) * (ink * lip + 0.68 * pool);
    return c + dust(uv, c) * 0.62;
}

// Scope. The actual triggered signal forms a luminous spine. The bass
// contour flows through translucent, twisting sheets of optical fibres.
float flowTraceAmp() {
    float split = show.w > 0.5 ? 0.68 : 1.0;
    return split * (0.123 + 0.104 * level() + 0.063 * thump() + 0.052 * cue.x - 0.044 * song.z + 0.025 * note());
}

float flowTraceWindow(float x) {
    return 0.46 + 0.54 * smoothstep(0.0, 0.24, min(x, 1.0 - x));
}

float flowTraceRun(float x) {
    return bell(abs(x - 0.5) - 0.90 * ages.x / tscale(), 0.071) * rhythm.y;
}

// Pin each echo to a captured row, then move it in perspective as it
// ages. The stride divides the ring length, keeping the rows continuous
// over the wrap. Only the trail reads history; the centre is live.
vec3 traceEchoes(vec2 uv) {
    vec2 p = uv - 0.5;
    float side = sign(p.y);
    float split = show.w > 0.5 ? 0.124 : 0.0;
    float drift = 0.25 * tm.x + fx.z * 6.28;
    float fan = 0.10 * cos(4.4 * p.x + drift) + 0.12 * sin(drift + 0.16 * barPhase());
    float spread = 0.40 + 0.11 * level() + 0.026 * snapLight() + 0.044 * thump()
                 + 0.082 * cue.x - 0.148 * song.z;
    vec3 tint = mix(keyCol.rgb, fillCol.rgb, side * 0.46 + 0.5);
    float front = ages2.x * 1.49 / tscale();
    float bass = ages.x * 1.38 / tscale();
    vec3 c = vec3(0.0);
    int layers = upTo(16);
    for (int j = 0; j < layers; ++j) {
        float age = float(j) * 4.0 + mod(hist.x, 4.0);
        float z = age / 64.0;
        float depth = z * (0.66 + 0.34 * z);
        float x = 0.5 + p.x / (1.0 + 1.7 * depth) + side * fan * depth;
        float row = (hist.x - age + 0.5) / hist.y;
        float contour = textureLod(histTex, vec2((x * 255.0 + 0.5) / 256.0, row), 0.0).a;
        float sampleY = (contour * 255.0 - 128.0) / 127.0;
        float bend = 0.074 * sin(p.x * 7.0 + side * 2.9 * z + drift) + side * fan * p.x;
        float centre = split + (spread - split) * depth + bend * z
                     + (0.027 + 0.044 * z) * sampleY * side;
        float d = abs(p.y) - centre;
        float w = 0.0016 + 0.0040 * z + 0.72 / res.w;
        float core = bell(d, w);
        float accent = bell(z - front, 0.077) + rhythm.y * bell(z - bass, 0.12);
        float zone = smoothstep(0.0, 0.27, z) * (1.0 - smoothstep(0.78, 1.0, z));
        float glow = (0.15 + 0.84 * abs(sampleY) + 0.24 * level() + 0.17 * note());
        float points = bell(fract(x * 65.0) - 0.5, 0.13);
        float beam = (0.44 + points + 0.61 * accent) * core + bell(d, w * 4.5) * 0.093;
        vec3 hue = mix(tint, accCol.rgb, 0.62 * z);
        c += hue * zone * glow * beam * (0.29 + 0.26 * strike() + 0.45 * accent);
    }
    return c * music();
}

vec3 traceLight(vec2 uv) {
    float x = uv.x;
    float amp = flowTraceAmp() * flowTraceWindow(x);
    vec2 signal = traces(x);
    float split = show.w > 0.5 ? 0.124 : 0.0;
    float d = abs(uv.y - 0.5 - amp * signal.x);
    float haze = uv.y - 0.5 - amp * signal.y;
    float pulse = flowTraceRun(x);
    vec3 hue = mix(keyCol.rgb, fillCol.rgb, smoothstep(-0.09, 0.09, haze));
    vec3 lampC = lamp(ledSoft(x, 0.035), hue) + hue * music() * 0.41;
    vec3 c = lampC * (0.72 * bell(d - split, 0.015) + 0.24 * bell(abs(haze) - split, 0.064))
           * (0.50 + 0.50 * level() + 0.85 * pulse);
    c += hue * music() * bell(haze, 0.27) * (0.015 + 0.034 * audio.y + 0.047 * cue.x);
    c += traceEchoes(uv);
    // A short phosphor trail makes the fine, fast-moving parts legible.
    vec2 q = 0.5 + (uv - 0.5) * exp(-tm.y * vec2(0.11, 0.54 + 1.2 * kickEnv()));
    return max(c, texture(prevTex, fbUV(q)).rgb * exp(-tm.y * 16.0));
}

vec3 flowSheet(vec2 uv, float side, float depth, float low) {
    float x = uv.x;
    float t = tm.x * 0.49 + fx.z * 6.28;
    float ph = 6.28 * x + t + side * (0.66 + depth * 1.34);
    float shape = sin(ph) + 0.36 * sin(ph * 1.93 - 1.32 * t);
    float spread = (0.15 + 0.13 * level() + 0.089 * cue.x + 0.047 * audio.x
                   + 0.058 * snapLight() + 0.039 * note() + 0.036 * thump())
                 * (1.0 - song.z * 0.70);
    float split = show.w > 0.5 ? 0.124 : 0.0;
    float origin = 0.5 + side * split + low * (0.92 - 0.52 * depth);
    float rear = traces(0.5 + (x - 0.5) * 0.71 + 0.11 * cos(ph * 0.75 + depth)).y;
    float span = side * spread * (0.52 + 0.64 * shape) * (1.0 - 0.21 * depth)
               + 0.112 * rear - 0.58 * low;
    // Perspective: pack more strands near the far rim. Where a sheet
    // turns edge-on, turn the undersampled fibres into a lit surface.
    float h = max(abs(span), 0.002);
    float v = (uv.y - origin) * sign(span) / h;
    float z = clamp(v, 0.0, 1.0);
    float phase = (0.56 * z + 0.44 * z * z) * (17.0 - 5.0 * depth);
    float aa = min(0.50, fwidth(phase) * 0.57);
    float wire = bell(fract(phase) - 0.5, 0.049 + aa) * (0.052 / (0.052 + aa));
    wire = mix(wire, 0.093, smoothstep(0.25, 0.5, aa));
    float cover = smoothstep(0.0, 0.09, v) * (1.0 - smoothstep(0.94, 1.0, v));
    float u = x + 0.17 * z * side;
    float light = 0.50 + 0.50 * cos(8.7 * u - 2.1 * t + 2.8 * z + depth);
    float pulse = bell(z - ages2.x * 2.85 / tscale(), 0.14);
    float run = flowTraceRun(u);
    float ray = run + 0.64 * pulse + cue.x + 0.81 * strike() * (1.0 - depth);
    vec3 hue = mix(keyCol.rgb, fillCol.rgb, side * 0.45 + 0.5);
    hue = mix(hue, accCol.rgb, z * (0.36 + 0.42 * light));
    vec3 col = hue * music() * 0.71 + lamp(led(x), hue) * 0.40;
    float gain = (0.31 + 0.51 * level() + 0.47 * ray) * (1.0 - 0.56 * depth);
    float rim = bell((uv.y - origin - span), 0.0012 + 0.62 * fwidth(origin + span));
    float sheen = 0.47 + 1.09 * light * light + 0.41 * song.z;
    vec3 sheet = col * gain * sheen * (cover * (wire * (1.56 - 0.56 * depth) + 0.037 + 0.075 * z)
                                      + 0.32 * rim);
    // The front lip catches the light as it turns. Carry the kick along
    // it and pick out individual fibres on the snare, leaving the back dim.
    float glint = 0.12 + light * light * 0.31 + (0.26 + 0.74 * cue.w) * (0.87 * run + 0.42 * pulse);
    vec3 lip = mix(hue, accCol.rgb, 0.54) * music();
    return sheet + lip * (1.0 - depth) * glint * (0.58 * rim + wire * cover * bell(z - 0.79, 0.17));
}

vec3 traceSharp(vec2 uv, vec3 base) {
    float x = uv.x;
    float amp = flowTraceAmp() * flowTraceWindow(x);
    vec2 signal = traces(x);
    float low = amp * signal.y;
    vec3 wings = flowSheet(uv, 1.0, 1.0, low) + flowSheet(uv, -1.0, 1.0, low);
    wings += flowSheet(uv, 1.0, 0.0, low) + flowSheet(uv, -1.0, 0.0, low);
    float y = uv.y - 0.5 - amp * signal.x;
    float split = show.w > 0.5 ? 0.124 : 0.0;
    float d = abs(y) - split;
    float thick = 0.0016 + min(0.014, 0.67 * fwidth(y));
    float pulse = flowTraceRun(x);
    vec3 hue = mix(keyCol.rgb, fillCol.rgb, x);
    vec3 strip = (y > 0.0 && show.w > 0.5) ? ledTop(x) : led(x);
    vec3 col = lamp(strip, hue) + hue * 0.43 * music();
    vec3 core = mix(col, vec3(music()), 0.33 + 0.25 * pulse);
    float shine = 0.83 + 0.52 * level() + 1.07 * pulse + 0.42 * cue.x + 0.53 * strike();
    vec3 lineC = core * bell(d, thick) + col * 0.29 * bell(d, 0.004 + 1.35 * thick);
    return base + wings + lineC * shine + dust(uv, base + wings) * 0.55;
}
