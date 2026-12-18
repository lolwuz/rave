// Shared by every fragment shader: the full-screen triangle's UV, the output and the one uniform block.

#ifndef NEBULA_VERTEX
layout(location = 0) in vec2 vUV;              // 0..1, y up
layout(location = 0) out vec4 fragColor;
#endif

layout(std140, binding = 0) uniform U {
    vec4 res;     // full w, full h, light-buffer w, light-buffer h (pixels)
    vec4 tm;      // time (s), dt (s), beat phase 0..1, bpm
    vec4 ages;    // seconds since kick, beat, drop, onset
    vec4 audio;   // bass, mid, treble, volume
    vec4 show;    // blinder hit, intensity, LED count, has top strip
    vec4 cfg;     // look, hdr output, scRGB value of SDR white, highlight peak (in SDR-white units)
    vec4 hist;    // newest history row (fractional), rows in the ring, rows per second, framebuffer y-up
    vec4 avg;     // average LED colour (linear), brightest LED
    vec4 bands[6];
    vec4 song;    // part level 0..1 (breakdown low, drop 1), lift 0..1 (first chorus .. last), build-up progress 0..1, seconds to the drop (-1 unknown)
    vec4 ages2;   // seconds since snare, hi-hat, downbeat, the part changed
    vec4 kicks;   // seconds since each of the last four kicks
    vec4 kseed;   // a random number per kick (stays with it)
    vec4 snares;  // the same for the last four snares
    vec4 sseed;
    vec4 fx;      // stereo balance -1..1, look fade 0..1, song seed 0..1, variation 0..1 (new per part)
    vec4 fx2;     // light moving on the strip: left half, right half (-1..1); title overlay alpha; tempo scale (1 = 120 BPM)
    vec4 keyCol;  // linear key colour, alpha = musical activity (1 for non-audio sources)
    vec4 fillCol; // alpha = song map opacity
    vec4 accCol;  // alpha = playhead x in the map texture (-1 while finding the position)
    vec4 beat;    // beats counted so far (whole; tm.z is the part after the point), beat in the bar 0..3, light wall pattern, music playing 0..1
    vec4 peaks[6]; // the spectrum bands' peaks: they jump up with the band and sink slowly
    vec4 wallfx;  // light wall hand-over: the pattern that is leaving, how far the hand-over is (0..1, 1 = done), its kind, how intense this turn is 0..1
    vec4 wallfx2; // second pattern (which, how much), music motion rate, palette richness
    vec4 wallfx3; // the patterns' own clock in beats: whole, the part after the point; the wall dips to black 0..1; the pad game's overlay 0..1
    vec4 gamefx;  // pad game, the newest hit that lights the wall: seconds ago, where (0..1 across the game's picture), how strong; show time 0..1
    vec4 gamefx2; // the hit before that: seconds ago, where, how strong; free
    vec4 cue;     // director's impact and pre-drop breath, beat lock (smoothed), allow sharp flashes
    vec4 rhythm;  // position in bars, kick strength, onset strength, music-driven light source
    vec4 accents; // bass and pulse, note attack, snare and treble, leading waveform edge
    vec4 harmony[3]; // pitch-class energy from C to B
    vec4 score;   // spectral centroid, progress to mapped snare / kick (-1 if none), smooth section variation
    vec4 aim;     // seed at next snare / kick, initialise particle positions, chorus / drop opening
    vec4 lens;    // build zoom, kick zoom, shock ring strength, bloom gain
    vec4 drift;   // integrated bass, mids, highs and overall motion in seconds
    vec4 voices[24]; // live height, falling crest, attack, sustained level
    vec4 flex;    // damped motion of the bass, mids, treble and build
    vec4 travel;  // camera distance, signed speed, musical drive, push/pull
    vec4 melody;  // signed pitch, confidence, signed interval, note attack
    vec4 arrange; // fullness, return of the bass, harmonic change, anticipation
    vec4 motif;   // recurring shape, reprise strength, signed bank, opening
    vec4 timbre;  // bass, middle and treble presence, bass impact
    vec4 songLine[4]; // the last 1.5 seconds of the lead contour, newest first
    vec4 kickBass;    // peak low end in the first 50 ms of each hit, in kicks order
    vec4 bedDrift;    // integrated layer phases that coast when the backing thins
    vec4 bedPath;     // corresponding distance, signed speed, fullness and clock rate
    vec4 restPath;    // distance, speed, short break strength, time with short breaks held
    vec4 bassTrace[24]; // 48 (pitch, presence) samples, 40 ms apart, newest first
    vec4 bassCue;       // mapped, note attack, chord root, chord change
    vec4 orchestra;     // chord quality, inversion, singing, section intensity
    vec4 ensemble;      // guitar, piano, strings, synth
    vec4 performance;   // player's pluck, streak, miss, second player
    vec4 kit;           // snare, tom, crash envelopes, seventh or suspended chord
    vec4 movement;      // key, solo, mood energy, approach to the next section
    // Additional parts fade from zero, the live-only and game neutral state.
    vec4 players;       // guitar, keys, strings, synth
    vec4 backingParts;  // winds, singing, bass, drums
    vec4 voicing;       // circle of fifths xy, major/minor, extension/inversion
    vec4 spot;          // lead strength, signed pitch, guitar (+)/keys (-), attack
    vec4 chordNotes[3]; // individual chord tones, C through B
};

const float PI = 3.14159265;

// Each look assigns its own gestures to these parts. Follow live dynamics
// within the classifier's half-second windows. Keep the lead independent
// of the mix (a solo can be tagged even with no instrument frame).
vec4 playing() {
    return players * (.84 + .16 * audio.y);
}
float lowPart() {
    return backingParts.z * (.48 + .31 * bassTrace[0].y + .21 * bassCue.y);
}
float drumPart() {
    return backingParts.w * (.24 + .76 * max(kit.x, max(kit.y, kit.z)));
}
float rootTurn() { return .64 * voicing.x + .46 * voicing.y + .28 * voicing.z; }
float soloLift() { return spot.x + .5 * spot.y + .26 * spot.z; }
float chordTone(float lane) {
    int i = int(mod(floor(lane), 12.));
    return chordNotes[i >> 2][i & 3];
}
float aspect() { return res.x / max(res.y, 1.0); }
// Bring out fine detail as the shorter dimension grows beyond HD.
float detailScale() { return smoothstep(640., 1560., min(res.x, res.y)); }
// Shorten the journey between beats. Phase, hit ages and light decay
// stay in real time, as does the response to a new note.
float motionRate() { return wallfx2.z; }
// sample a texture we rendered ourselves at the logical position uv (y up)
vec2 fbUV(vec2 uv) { return vec2(uv.x, hist.w > 0.5 ? uv.y : 1.0 - uv.y); }
float luma(vec3 c) { return dot(c, vec3(0.2126, 0.7152, 0.0722)); }

// Expose a dark swatch without altering the ratios of its channels.
// The same exposure is used by the liquid, light and particle passes.
vec3 showTint(vec3 rgb) {
    return rgb / (.24 + 1.05 * max(rgb.r, max(rgb.g, rgb.b)));
}

float hash12(vec2 p) {
    vec3 p3 = fract(vec3(p.xyx) * 0.1031);
    p3 += dot(p3, p3.yzx + 33.33);
    return fract((p3.x + p3.y) * p3.z);
}

// A continuous trace of the lead. Delay it along a surface to show the
// shape of a phrase even after the player has moved on to the next note.
float leadAt(float secondsAgo) {
    float index = clamp(secondsAgo * 10., 0., 15.);
    int lo = min(14, int(index));
    int hi = lo + 1;
    return mix(songLine[lo >> 2][lo & 3], songLine[hi >> 2][hi & 3], index - float(lo));
}
