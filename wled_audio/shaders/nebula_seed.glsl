// Each row is a filament passing through a common time-varying field.
// Neighbouring filaments enter at slightly different times, so turbulence
// in the flow stretches and folds the strands into luminous sheets.
const float SWARM_LIFE = 5.2;
// Reserve one row of free grains per spectrum band. They peel off the
// live filaments, then keep flying independently towards the camera.
const int SWARM_BANDS = 24;
const float GRAIN_LIFE = 3.25;

// Released grains stay in the spatial layer of their parent strand.
int swarmParent(int column, int lane, int rows) {
    return (column * 17 + lane * 13) % rows;
}

vec3 swarmBand(int lane) {
    // Adjacent bands light neighbouring fifths, like the Notes strip.
    int pc = (lane * 7) % 12;
    vec4 envelope = voices[lane];
    float power = 0.76 * envelope.x + 0.24 * envelope.y;
    float chord = harmony[pc >> 2][pc & 3];
    float hit = lane < 8 ? accents.x : (lane < 16 ? accents.y : accents.z);
    return vec3(power, chord, max(envelope.z, 0.63 * hit));
}

float grainSpeed(vec3 voice) {
    return motionRate() * (0.31 + 0.20 * song.x + dot(voice, vec3(0.38, 0.19, 0.34))
         + 0.71 * rhythm.y * exp(-ages.x * 9.0)) + 0.87 * cue.x;
}

float grainLaunch(float lane, float jitter) {
    return 0.36 + 0.19 * jitter + 0.13 * lane / 23.0;
}

vec3 swarmSource(float u, float stream, float age) {
    float x = 2.64 * (u - 0.5);
    float t = 0.51 * (drift.y - age) + fx.z * 6.28;
    float y = 0.24 * sin(3.5 * x + t) + 0.12 * sin(6.7 * x - 1.53 * t);
    float z = 0.32 * cos(2.6 * x - 0.63 * t) + 0.06 * sin(9.4 * x + t);
    // The pair of emitters folds into the same braid on a reprise.
    float weave = 5.2 * x + 6.28 * motif.x;
    float radius = .11 * motif.y + .063 * motif.w;
    vec2 pair = vec2(y, z + .15) + radius * vec2(sin(weave), cos(weave));
    return vec3(x, stream * pair);
}

// Cross-axis waves provide curl at two scales. Steering comes from the
// moving strip, depth turbulence from treble and vertical lift from bass.
vec3 swarmCurrent(vec3 p) {
    vec3 phase = vec3(0.33, -0.39, 0.42) * drift.xyz + fx.z * vec3(5.3, 3.4, 6.1);
    vec3 q = p * vec3(3.7, 4.7, 4.3);
    vec3 slow = sin(q.yzx + phase) + 0.78 * cos(q.zxy - phase.yzx);
    vec3 curl = sin(2.39 * q.zxy + 1.31 * phase.yzx + slow.yzx);
    vec3 v = slow * vec3(0.19, 0.166, 0.2) + curl * (0.046 + 0.021 * score.x);
    v.x += 0.13 * mix(fx2.x, fx2.y, smoothstep(-0.2, 0.2, p.x));
    v.y += 0.16 * accents.x * sin(6.1 * p.x + phase.z);
    v.z += 0.23 * accents.z * cos(8.7 * p.y - phase.x);
    // Wind the filaments around a pitch-dependent column. Their inertia
    // keeps the old curve moving as a new note pulls the flow sideways.
    vec2 d = p.xy - vec2(.48 * melody.x, .19 * motif.z + .23 * p.z);
    float capture = 1. / (1. + 6.8 * dot(d, d));
    float turn = (.94 * melody.y + 1.7 * melody.w) * (.36 + .64 * motif.x);
    v.xy += capture * (turn * vec2(-d.y, d.x)
          + (.86 * timbre.w - .37 * melody.y - .58 * arrange.w) * d);
    v.z += capture * (.53 * melody.w + .61 * arrange.y);
    v += (0.59 * cue.x - 0.27 * song.z) * p;
    return v - (0.093 + 0.054 * dot(p, p)) * p;
}

vec3 grainVelocity(vec3 p, int lane, float seed, vec3 voice) {
    vec3 current = swarmCurrent(p);
    float angle = seed * 6.283 + 0.38 * drift.y;
    float scatter = .046 + (.13 + .15 * timbre.z) * voice.z;
    vec2 spread = vec2(cos(angle), sin(angle)) * scatter;
    float launch = grainLaunch(float(lane), seed) + .21 * timbre.w + .32 * arrange.y;
    return vec3(.74 * current.xy + spread, launch + .15 * current.z);
}
