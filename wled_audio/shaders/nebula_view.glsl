// The same simulation folds into four successive banks. Each repeats
// outside the visible range on either end of the camera's flight.
const float SWARM_RANGE = 5.2;
const float SWARM_STRIDE = 1.65;
const float SWARM_FOCAL = 1.92;

vec2 swarmEye(float distanceAlong) {
    float ph = 6.28 * fx.z;
    return vec2(0.123 * sin(0.71 * distanceAlong + ph), 0.086 * cos(0.52 * distanceAlong - ph))
         + vec2(0.035 * fx.x, 0.062 * travel.w);
}

vec3 swarmView(vec3 p, float bank) {
    float a = 0.39 * sin(drift.w * 0.25 + 6.28 * fx.z) + 0.37 * motif.z;
    p.yz = mat2(cos(a), sin(a), -sin(a), cos(a)) * p.yz;
    // The four banks share a spine. Fold tightly around it in a solo,
    // then fan the sheets out on the return without losing their shape.
    float breadth = .42 + .24 * arrange.x + .21 * motif.w + .19 * arrange.y;
    float spine = .18 * sin(3.6 * p.x + 6.28 * motif.x - .36 * drift.y);
    // Each family lifts its own depth bank, then the banks braid
    // into a single moving spine behind an instrumental lead.
    vec4 lane = bank - vec4(0., 1., 2., 3.);
    float lift = dot(playing(), exp(-lane*lane*3.));
    breadth *= 1. + .24 * lift - .48 * spot.x + .11 * lowPart();
    lift += .17 * drumPart();
    spine += .11 * lift + .17 * soloLift() + .067 * backingParts.x;
    spine += .083 * (voicing.z + voicing.w) * sin(5. * p.x + bank);
    p.y = breadth * p.y + spine + .11 * (bank - 1.5) * motif.w;
    float b = .17 * sin(p.x * 2.3 - drift.x * .21) + .23 * cos(.14 * drift.z)
            + (.12 + .23 * motif.w) * (bank - 1.5) + .23 * motif.z;
    b += .24 * rootTurn() + .26 * lift * (bank - 1.5);
    p.xy = mat2(cos(b), sin(b), -sin(b), cos(b)) * p.xy;
    vec2 fold = sin(p.yx * vec2(5.1, 4.3) + p.z * 2.4 + vec2(0.29, -0.34) * drift.yz);
    p.xy += fold * (0.063 + 0.013 * accents.y);
    return vec3(p.xy, 0.51 * p.z);
}

// Choose a depth in the cloud. Adjacent banks trade the key light
// smoothly as the camera passes through them in either direction.
float swarmFocus(float z) {
    float d = z - (2.24 + .48 * travel.w + .52 * arrange.w);
    return exp(-d * d * (1.36 - .66 * motif.w));
}

float swarmLens(float distanceAhead) {
    return SWARM_FOCAL / max(0.30, distanceAhead);
}

float swarmVisibility(float distanceAhead) {
    return smoothstep(0.23, 0.61, distanceAhead)
         * (1.0 - smoothstep(SWARM_RANGE - 1.12, SWARM_RANGE, distanceAhead));
}

// A returning bass line lights the far sheets first and runs through
// the four layers towards the eye.
float swarmFront(float z) {
    float gap = z - (SWARM_RANGE - .5) * arrange.y;
    return exp(-2.39 * gap * gap) * smoothstep(.0, .35, arrange.y);
}

// Two sheets of light: one rolls across a bar; the other parts on a
// snare. Their tilted planes intersect the front and back at different
// times, revealing the depth between otherwise overlapping filaments.
vec2 swarmLights(vec3 view) {
    float roll = sin(PI * rhythm.x + 6.28 * fx.z);
    float across = dot(view, vec3(0.91, 0.44, -0.31)) - 0.78 * roll;
    float age = ages2.x / max(0.35, fx2.w);
    float split = abs(dot(view, vec3(0.89, -0.56, 0.19))) - 2.45 * age;
    float beam = exp(-64.0 * across * across);
    float flash = exp(-98.0 * split * split - 2.1 * age) * (0.36 + 0.64 * cue.w);
    return vec2(beam, flash);
}
