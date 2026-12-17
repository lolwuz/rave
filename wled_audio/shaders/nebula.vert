#version 440
#define NEBULA_VERTEX
#include "base.glsl"
#include "nebula_seed.glsl"
#include "nebula_view.glsl"

layout(binding = 1) uniform sampler2D swarm;
layout(binding = 2) uniform sampler2D strip;
layout(location = 0) out vec2 local;
layout(location = 1) out vec4 radiance;
layout(location = 2) out float sparkle;

vec3 swarmLed(float t) {
    vec2 ledUV = vec2(clamp(t * show.z, 0.5, max(0.5, show.z - 0.5)) / 256.0, 0.125);
    return pow(textureLod(strip, ledUV, 0.0).rgb, vec3(2.2));
}

// The fibre carries its own piece of the song's gradient. Sample the
// palette row here too, since the particles have a separate pipeline.
vec3 swarmColour(float along, float depth, float lead) {
    vec2 uv = vec2((.5 + 255. * clamp(along, 0., 1.)) / 256., .625);
    vec3 dyed = showTint(pow(textureLod(strip, uv, 0.).rgb, vec3(2.2)));
    vec3 anchor = mix(fillCol.rgb, keyCol.rgb, depth);
    vec3 thread = mix(showTint(anchor), dyed, .31);
    return mix(thread, showTint(accCol.rgb), min(.93, lead));
}

// Read the phrase along the rows of the simulation. A high note
// selects a different piece of the *same* folded filament, and stays
// attached to it as the neighbouring rows light up in succession.
float swarmLead(float t, float delay) {
    float pitch = leadAt(delay);
    float d = t - .5 - .19 * pitch;
    float reply = t - .5 + .19 * pitch + .11 * motif.z;
    return melody.y * (exp(-328. * d * d) + .61 * motif.y * exp(-355. * reply * reply));
}

void swarmQuad(vec2 p, vec2 delta, float rad, vec3 light) {
    float len = length(delta);
    vec2 along = len > 0.00001 ? delta / len : vec2(1.0, 0.0);
    vec2 across = vec2(-along.y, along.x);
    float widthUV = rad / res.w;
    radiance = vec4(light, len / widthUV);
    local = vec2(mix(-1.0, radiance.w + 1.0, float(gl_VertexIndex & 1)), float(gl_VertexIndex >> 1) * 2.0 - 1.0);
    vec2 uv = 0.5 + (p + widthUV * (local.x * along + local.y * across)) / vec2(aspect(), 1.0);
    gl_Position = vec4(uv * 2.0 - 1.0, 0.0, 1.0);
}

void swarmGrain(ivec2 id, int lane, vec4 a, float bank, vec3 view, float z, vec2 p, vec2 lights) {
    float seed = hash12(vec2(id) + fx.z * 32.0);
    vec3 voice = swarmBand(lane);
    float age = a.w / GRAIN_LIFE;
    float visible = smoothstep(0.0, 0.12, age) * (1.0 - smoothstep(0.76, 1.0, age))
                  * swarmVisibility(z);
    float near = 1.0 - smoothstep(0.39, 3.8, z);
    float band = float(lane) / 23.0;
    float solo = swarmLead(.18 + .64 * band, age * 1.5);
    float lift = swarmFront(z);
    float beatHit = voice.z;
    if (lane >= 16) beatHit = max(beatHit, exp(-17.0 * ages2.y) * beat.w * rhythm.w);
    float sweep = lights.x * 1.36 + lights.y * 2.35;
    float response = .08 + .58 * voice.x + .76 * voice.y + .85 * beatHit;
    response *= .38 + .47 * arrange.x + solo * (.52 + .73 * melody.w) + .38 * lift;
    float flicker = 0.66 + 0.34 * cos(8.5 * drift.z + 75.0 * seed);
    float power = visible * response * (0.16 + 1.04 * near + sweep) * flicker;
    float focus = swarmFocus(z);
    float glint = smoothstep(.83, .985, seed) * (.26 + .81 * beatHit + solo);
    power *= .21 + .6 * focus + .38 * timbre.z + .42 * lift + 1.24 * glint;
    vec3 colour = swarmColour(band, near, .27 * beatHit + .79 * solo);
    colour += vec3(.12 * near * beatHit + .084 * glint);
    colour = colour * (beat.w * rhythm.w + .46 * avg.a) + .29 * swarmLed(band);

    // Project the previous point on the trajectory for a short tapered
    // streak. Bass grains are heavier, while treble breaks into pinpricks.
    float bass = 1.0 - smoothstep(0.08, 0.46, band);
    float shutter = max(0.018, 1.5 * min(tm.y, 0.033)) + 0.022 * bass * beatHit + 0.014 * cue.x;
    // Reconstruct the camera at shutter open using signed velocity. Keep
    // the same depth interval at the seam, even when reversing direction.
    float run = min(abs(travel.y), 2.5);
    shutter += .005 * run + .019 * lift;
    float advance = SWARM_STRIDE * shutter * travel.y;
    vec3 start = swarmView(a.xyz - shutter * grainSpeed(voice) * grainVelocity(a.xyz, lane, seed, voice), bank);
    vec2 tail = (start.xy - swarmEye(SWARM_STRIDE * travel.x - advance))
              * swarmLens(z + advance + view.z - start.z) - p;
    tail *= min(1.0, (0.046 + 0.021 * run) / max(length(tail), 0.0001));
    float size = (2.76 + 1.3 * bass + 3.61 * seed * seed) * clamp(swarmLens(z), 0.59, 2.8);
    float extent = size * (1.0 + 0.39 * beatHit + 0.16 * sweep) * res.w / 720.0;
    // Let the lens settle on the melody as the accompaniment recedes.
    // Spread each distant glint over a wider area at lower radiance.
    float blur = 1. + (.31 + .91 * (1. - arrange.x)) * (1. - focus);
    float rad = max(2.45, extent) * blur;
    sparkle = 0.05 + smoothstep(0.72, 0.99, seed) * (0.31 + sweep + beatHit + 0.95 * voice.y);
    power *= (0.54 + 0.78 * seed) * clamp(tm.y * 60.0, 0.28, 1.7) / (1.0 + 0.38 * run);
    swarmQuad(p, tail, rad, colour * power * (extent / rad) * (1.8 + 0.39 * sparkle) / blur);
}

void main() {
    ivec2 grid = textureSize(swarm, 0);
    int width = grid.x;
    ivec2 id = ivec2(gl_InstanceIndex % width, gl_InstanceIndex / width);
    vec4 a = texelFetch(swarm, id, 0);
    int rows = grid.y - SWARM_BANDS;
    int lane = id.y - rows;
    int row = lane >= 0 ? swarmParent(id.x, lane, rows) : id.y;
    float bank = float((row * 8 / rows) % 4);
    float cam = SWARM_STRIDE * travel.x;
    float bankDepth = mod((bank + 0.55) * SWARM_RANGE * 0.25 - cam, SWARM_RANGE);
    vec2 eye = swarmEye(cam);
    vec3 view = swarmView(a.xyz, bank);
    float z = bankDepth - view.z;
    // Individual grains wrap freely. Connected vertices wrap as one unit
    // so no line can bridge the front and back of the volume.
    if (lane >= 0) z = mod(z, SWARM_RANGE);
    vec2 p = (view.xy - eye) * swarmLens(z);
    // A visible grain has at most a short tail. Invisible banks and
    // points behind the eye can be discarded before expanding the quad.
    sparkle = 0.0;
    radiance = vec4(0.0);
    local = vec2(0.0);
    gl_Position = vec4(2.0, 2.0, 0.0, 1.0);
    if (swarmVisibility(z) == 0.0 || (lane < 0 && swarmVisibility(bankDepth) == 0.0)) return;
    if (any(greaterThan(abs(p), 0.5 * vec2(aspect(), 1.0) + 0.25))) return;
    vec2 lights = swarmLights(vec3(view.xy, 0.47 * (2.1 - z)));
    if (lane >= 0) {
        swarmGrain(id, lane, a, bank, view, z, p, lights);
        return;
    }
    vec4 b = texelFetch(swarm, ivec2(min(id.x + 1, width - 1), id.y), 0);
    vec3 other = swarmView(b.xyz, bank);
    float z2 = bankDepth - other.z;
    vec2 delta = (other.xy - eye) * swarmLens(z2) - p;
    float len = length(delta);
    float projection = swarmLens(0.5 * (z + z2));
    float seed = hash12(vec2(float(id.y) + fx.z, 7.85));
    float age = a.w / SWARM_LIFE;
    float opacity = smoothstep(0.0, 0.085, age) * (1.0 - smoothstep(0.74, 1.0, age));
    // Let overstretched fibres fray rather than cutting across the picture.
    float stretch = len / clamp(projection, 0.82, 2.3);
    opacity *= 1.0 - smoothstep(0.031, 0.073, stretch);
    opacity *= min(swarmVisibility(bankDepth), min(swarmVisibility(z), swarmVisibility(z2)));
    if (opacity <= 0.0) return;
    float glow = seed * seed;
    float depth = 1.0 - smoothstep(0.55, 4.5, z);
    float span = (1.37 + 4.6 * glow) * clamp(projection, 0.59, 2.45) * res.w / 720.0;
    float rad = max(1.43, span);
    // The strand's original strip coordinate stays attached as it folds.
    // Height follows each frequency's falling crest across successive
    // rows. A new attack lights its own section of the moving fabric.
    float t = (float(id.x) + 0.5) / float(width);
    float solo = swarmLead(t, 1.49 * age);
    float lift = swarmFront(z);
    float band = clamp((t - 0.18) * (23.0 / 0.64), 0.0, 23.0);
    int lo = int(band);
    vec4 envelope = mix(voices[lo], voices[min(lo + 1, 23)], fract(band));
    float crest = age - (0.13 + 0.59 * envelope.y);
    float crestLight = exp(-226.0 * crest * crest) * (envelope.y + 0.84 * envelope.z);
    float focus = swarmFocus(z);
    vec3 chroma = swarmColour(.67 * t + .33 * motif.x, depth, solo);
    vec3 ledLight = swarmLed(t);
    vec3 col = chroma * (beat.w * rhythm.w + 0.56 * avg.a) + 0.30 * ledLight;
    int pc = min(11, int(12.0 * t));
    float light = 0.068 + 0.049 * song.x + 0.08 * harmony[pc >> 2][pc & 3];
    float sweep = 1.31 * lights.x + 2.32 * lights.y;
    light *= .34 + .72 * depth + sweep + .81 * crestLight;
    light *= .21 + 1.05 * focus + .14 * arrange.x + .29 * lift;
    light *= .59 + .41 * arrange.x + .26 * travel.z;
    light *= 1. + (.45 + .28 * depth) * lift + (1.29 - .45 * arrange.x + 1.6 * melody.w + .62 * arrange.z) * solo;
    light *= 1.0 + 0.51 * accents.x + 0.68 * accents.y + 0.59 * accents.z + 0.42 * cue.x;
    light *= opacity * (span / rad) * (1.18 - 0.92 * glow) * clamp(tm.y * 60.0, 0.28, 2.5);
    swarmQuad(p, delta, rad, col * light);
}
