// Spectrum skyline. The meter faces, peak lights and the skyline they
// cast in the water use the same height field, including the rear tier.
const float QUAY = 0.248;
vec2 cityPoint(vec2 uv) {
    vec2 p = vec2((uv.x - 0.5) * aspect(), uv.y - QUAY);
    if (p.y < 0.0) {
        float z = -p.y / QUAY;
        float chop = vnoise(p * vec2(22.0, 670.0) + vec2(tm.x * 0.4, -tm.x * 1.4)) - 0.5;
        p.x += chop * (0.008 + 0.064 * z);
        p.y = -p.y * (1.63 + 0.49 * chop);
    }
    return p;
}
vec3 citySky(vec2 p) {
    float ph = barPhase();
    vec2 q = p - vec2(0.043 * sin(ph * 0.125), 0.416 + 0.035 * level() + 0.048 * song.z);
    q.x += 0.022 * fx.x;
    float r = length(q);
    float radius = (0.145 + 0.020 * audio.x + 0.026 * cue.x - 0.041 * song.z) * min(1.0, aspect() * 1.12);
    float edge = r - radius;
    // A rotating ring system over a night skyline. Its far half is
    // occluded by the planet. The tilt follows a four-bar phrase.
    float tilt = -0.29 + 0.14 * sin(ph * 0.25);
    vec2 orbit = mat2(cos(tilt), sin(tilt), -sin(tilt), cos(tilt)) * q;
    float aa = max(0.0007, 0.84 / res.w);
    float disc = 1.0 - smoothstep(-aa, aa, edge);
    vec3 normal = vec3(orbit / radius, sqrt(max(0.0, 1.0 - dot(q, q) / (radius * radius))));
    float sun = max(dot(normal, normalize(vec3(0.77, 0.44, -0.26 + 0.26 * cue.x))), 0.0);
    float clouds = fbm(vec2(orbit.x * 6.0 + tm.x * 0.092, orbit.y * 46.0 - normal.z * 1.8));
    vec3 rim = mix(keyCol.rgb, mix(accCol.rgb, vec3(1.0), 0.21), smoothstep(-0.72, 0.91, normal.x));
    vec3 c = fillCol.rgb * (0.12 + level() * 0.33) * bell(p.y - 0.11, 0.231);
    c += rim * (0.074 + 0.23 * song.z + 0.28 * cue.x) * bell(edge, 0.124);
    vec2 sky = p * 38.0;
    float rand = hash12(floor(sky) + 32.0 * fx.z);
    vec2 offset = 0.12 + 0.76 * fract(rand * vec2(39.1, 213.0));
    c += mix(accCol.rgb, vec3(1.0), 0.6) * smoothstep(0.86, 1.0, rand)
       * bell(length(fract(sky) - offset), 0.034 + aa * 22.0) * (0.42 + 0.62 * hatEnv());
    c = mix(c, rim * (0.013 + sun * (0.21 + clouds * clouds * 1.54)), disc);
    c += rim * (0.78 * bell(edge, 0.0014 + aa) + 0.12 * bell(edge, 0.012));
    vec2 ellipse = orbit / vec2(1.0, 0.19 + 0.052 * sin(ph * 0.125));
    float lane = length(ellipse) / radius;
    float start = 1.29 + 0.17 * kickEnv();
    float w = smoothstep(start, start + 0.08, lane) * (1.0 - smoothstep(2.13, 2.32, lane));
    float turn = atan(ellipse.y, ellipse.x + 0.0001);
    float sparkle = 0.5 + 0.5 * cos(turn * 5.0 - ph - 0.7 * lane);
    float stripes = (0.32 + 0.38 * sin(lane * 34.0)) * (0.7 + 0.24 * sparkle);
    float rails = bell(lane - start, 0.028) + 0.6 * bell(lane - 2.41, 0.022);
    float rings = (0.32 + stripes + 0.44 * sparkle) * w + rails;
    float light = 0.26 + 0.31 * level() + 0.25 * snareEnv() + 0.35 * song.z;
    c += mix(keyCol.rgb, rim, 0.67) * rings * (orbit.y > 0.0 ? 1.0 - disc : 1.0) * light;
    return c * music();
}

vec3 cityTier(vec2 p, vec3 behind, bool near, bool fine) {
    float unit = clamp(aspect() / (near ? 40.0 : 68.0), near ? 0.032 : 0.018, near ? 0.062 : 0.039);
    float u = p.x / unit + (near ? 0.0 : 0.5);
    float id = floor(u);
    float x = 0.5 + (id + (near ? 0.5 : 0.0)) * unit / aspect();
    float f = clamp(abs(x - 0.5) * 2.0, 0.0, 1.0);
    // Low frequencies sit just outside the clear central sightline.
    float bin = near ? abs(f - 0.28) / 0.72 : 1.0 - f;
    vec3 signal = near ? led(x) : histAt(x, 0.17 + 0.33 * f);
    float gain = max(max(signal.r, signal.b), signal.g);
    float meter = mix(sqrt(gain), bandAt(bin), music());
    // Near towers carry the bass, the back row answers the upper notes.
    float lift = mix(thump(), snapLight(), bin) * (near ? 0.24 : 0.16) + 0.18 * note();
    meter += (1.0 - meter) * lift;
    float peak = mix(meter, max(peakAt(bin), meter), music());
    float rand = hash12(vec2(id, near ? 14.0 : 7.0));
    float profile = (near ? 0.46 : 0.28) * (0.32 + 0.68 * smoothstep(0.04, 0.46, f));
    profile *= (0.65 + 0.51 * rand) * (0.8 + 0.24 * level() + 0.21 * cue.x);
    float low = (near ? 0.011 : 0.061) + 0.044 * rand;
    float h = low + meter * profile;
    float pk = low + peak * profile;
    float face = fract(u) - 0.5;
    float side = face * sign(p.x);
    float top = p.y - unit * (0.13 - abs(side - 0.19) * 0.32);
    float halfW = near ? 0.417 : 0.48;
    float aa = 1.0 / res.y;
    float wall = 1.0 - smoothstep(halfW - aa / unit, halfW, abs(face));
    float alpha = (1.0 - smoothstep(h - aa, h + aa, top)) * wall;
    float lit = smoothstep(-0.43, 0.44, side);
    float zap = bell(f - ages2.z * 1.32 / tscale(), 0.12);
    vec3 hue = mix(fillCol.rgb, keyCol.rgb, 0.20 + rand * 0.64);
    vec3 tint = mix(hue * music(), signal / max(gain, 0.32), 0.67);
    vec3 windows = (near ? 1.0 : 0.47) * (lamp(signal, hue) + tint * 0.33);
    vec3 lip = mix(accCol.rgb, vec3(1.0), 0.40) * music() + 0.43 * signal;
    float brightest = (near ? 1.0 : 0.38) * (0.43 + 0.48 * snapLight() + 0.69 * zap + 0.36 * strike());
    if (fine) {
        float y = p.y / unit * 3.8;
        float levelY = floor(y);
        float win = smoothstep(0.08, 0.24, abs(fract(y) - 0.5));
        float block = 0.39 + 0.61 * hash12(vec2(levelY, id));
        float mask = mix(win * block, 0.37, smoothstep(0.18, 0.80, aa * 3.8 / unit));
        float ledge = bell(side - 0.20, aa / unit + 0.024);
        windows *= (0.075 + mask) * (side > 0.20 ? 0.26 : 0.41 + 0.69 * lit);
        windows *= (0.24 + 0.88 * p.y / max(h, 0.01)) * (0.48 + 0.46 * thump() + 0.76 * lift);
        windows += lip * mask * 0.52 * strike() * bell(top - 0.75 * h, 0.032);
        windows += lip * (0.10 * ledge + 0.44 * bell(top - h, 0.003 + aa));
    } else {
        windows *= 0.26 + 0.16 * lit;
    }
    vec3 c = mix(behind, windows, alpha);
    // Falling caps are separate from the roofs. Meter peaks hang in air.
    float cap = bell(top - pk - 0.009, (fine ? 0.0016 : 0.009) + aa);
    return c + lip * cap * wall * brightest * (fine ? 1.0 : 0.26);
}
vec3 cityScene(vec2 uv, bool fine) {
    vec2 p = cityPoint(uv);
    vec3 c = fine ? vec3(0.0) : citySky(p);
    c = cityTier(p, c, false, fine);
    c = cityTier(p, c, true, fine);
    float z = max(0.0, QUAY - uv.y);
    if (z > 0.0) {
        float glint = hash12(floor(uv * vec2(130.0, res.y * 0.75)));
        c *= (0.15 + 0.43 * glint) * exp(-z * 4.5);
        float line = bell(z - ages.x * 0.54 / tscale(), 0.012) * rhythm.y;
        c += music() * mix(accCol.rgb, keyCol.rgb, glint) * glint * glint * line * 0.24;
    }
    c += lamp(led(uv.x), keyCol.rgb) * bell(p.y, fine ? 0.003 : 0.043) * (0.43 + 0.45 * kickEnv());
    return c;
}
