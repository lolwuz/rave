#version 440
layout(location = 0) in vec2 local;
layout(location = 1) in vec4 radiance;
layout(location = 2) in float sparkle;
layout(location = 0) out vec4 fragColor;

void main() {
    if (sparkle > 0.0) {
        // Spread the hot core into a short exposure at speed. This keeps
        // a single fast-moving grain from drawing a dotted chain of heads.
        float speed = smoothstep(0.32, 1.7, radiance.w);
        float r2 = dot(local, local);
        float head = exp(-54.0 * r2) * (1.0 - 0.85 * speed);
        vec2 axis = abs(local);
        float ray = exp(-29.0 * min(axis.x, axis.y) - 3.4 * max(axis.x, axis.y));
        float end = local.x - clamp(local.x, 0.0, radiance.w);
        float d2 = end * end + local.y * local.y;
        float tail = exp(-67.0 * d2) * (0.39 + 0.43 * speed) + 0.05 * exp(-7.0 * d2);
        fragColor = vec4(radiance.rgb * (head + tail + 0.7 * sparkle * ray), 0.0);
        return;
    }
    // Smooth capsule caps at adjacent particles keep bent strands connected.
    float x = local.x - clamp(local.x, 0.0, radiance.w);
    float d = x * x + local.y * local.y;
    float strand = exp(-12.0 * d) + 0.146 * exp(-3.8 * d);
    fragColor = vec4(radiance.rgb * strand, 0.0);
}
