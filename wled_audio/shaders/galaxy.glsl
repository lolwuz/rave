// Swarm. The light pass lays down the fluid wake. GPU particle strands
// are injected into this same buffer before it becomes next frame's input.
#include "nebula_seed.glsl"
#include "nebula_view.glsl"

vec3 swarmLight(vec2 uv) {
    vec2 p = plane(uv);
    float cam = SWARM_STRIDE * travel.x;
    float dt = min(tm.y, 0.05);
    float advance = dt * SWARM_STRIDE * travel.y;
    vec2 eye = swarmEye(cam);
    float t = drift.w * 0.41 + 5.4 * fx.z;
    // Sample the vapour behind the nearest strands in world space. Carry
    // the residual light along the camera path as it moves in either direction.
    float z = 2.39 - 0.38 * travel.w + 0.15 * sin(4.0 * p.y + t);
    vec2 sheet = p * (z / SWARM_FOCAL) + eye;
    vec3 current = swarmCurrent(vec3(sheet, 0.36 * sin(4.0 * sheet.y + t - 0.62 * cam)));
    vec2 old = (sheet - dt * current.xy - swarmEye(cam - advance)) * swarmLens(z + advance);
    vec2 back = 0.5 + old / vec2(aspect(), 1.0);
    // A faster pass shortens the exposure to preserve distinct highlights.
    vec3 wake = echoAt(back, 5.25 + 2.3 * song.z + 3.78 * abs(travel.y));
    // Let the saturated fibres linger. Neutral light, from a flying
    // grain's bright core or a dense overlap, falls off more quickly.
    float neutral = min(wake.r, min(wake.g, wake.b));
    wake /= 1.0 + dt * (18.0 + 8.0 * travel.z) * neutral;
    wake *= inversesqrt(1.0 + dt * 10.0 * dot(wake, wake));

    // A cross-section of the turbulent field shines between the strands.
    vec2 q = sheet + current.xy * 0.48;
    q += 0.11 * sin(5.8 * q.yx + vec2(t, -0.81 * t) + 2.7 * current.z);
    q += 0.052 * sin(11.9 * q.yx + vec2(-t, 0.52 * t) + sin(q * 7.3));
    q += 0.022 * cos(24.8 * q.yx - 0.84 * t + sin(9.7 * q));
    float fold = q.y + 0.22 * cos(q.x * 4.9 + t) + 0.18 * current.z;
    float silk = bell(fold, 0.125) + 0.28 * bell(fold, 0.44);
    vec3 tint = dye(.17 * q.x + .21 * fold + .53 * motif.x);
    vec2 beams = swarmLights(vec3(sheet, 0.35 * fold));
    float energy = 0.14 + 0.16 * level() + 0.33 * thump() + 0.21 * note() + 0.25 * snapLight();
    energy *= .56 + .48 * arrange.x + .48 * swarmFront(z);
    energy *= 0.61 + 1.43 * beams.x + 2.03 * beams.y;
    vec3 haze = tint * energy * silk * (.14 + .12 * motif.w);
    // Narrow shafts are only visible where the beam strikes the moving
    // vapour. The particles use this same beam at their actual depth.
    float shaft = beams.x * beams.x * (0.15 + 0.53 * note()) + 0.69 * beams.y;
    haze += dye(.15 + q.y * .21 + .35 * motif.x) * shaft * (.046 + .18 * silk);
    // A dense fold absorbs the fading trails behind it. The live
    // strands are drawn afterwards and emerge intact in front of it.
    float lee = bell(fold + .16, .19) * smoothstep(-.2, .53, current.z + .24);
    wake *= exp(-dt * (8. + 13. * arrange.w) * lee);
    return wake + haze * min(tm.y * 6.0, 0.27);
}

vec3 swarmSharp(vec2 uv, vec3 base) {
    float d = luma(base);
    // Iridescent fringes pick up the local density gradient rather than
    // drawing any fixed contours in screen space.
    vec2 slope = vec2(dFdx(d), dFdy(d)) * res.xy;
    float edge = smoothstep(2.0, 80.0, length(slope));
    vec3 rim = dye(.11 + .37 * motif.x + .13 * d);
    float lift = .03 + .13 * note() + .16 * snapLight();
    float peak = max(base.r, max(base.g, base.b));
    float white = min(base.r, min(base.g, base.b));
    vec3 threads = base * (.86 + .32 * thump()) / (1. + .24 * peak + .26 * white);
    return threads + rim * edge * lift;
}
