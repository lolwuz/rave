#version 440
#include "base.glsl"
#include "nebula_seed.glsl"
layout(binding = 1) uniform sampler2D previousState;

void main() {
    ivec2 id = ivec2(gl_FragCoord.xy);
    vec2 grid = vec2(textureSize(previousState, 0));
    vec4 old = texelFetch(previousState, id, 0);
    float stream = float(id.y & 1) * 2.0 - 1.0;
    float u = float(id.x) / (grid.x - 1.0);
    int rows = int(grid.y) - SWARM_BANDS;
    if (id.y >= rows) {
        int lane = id.y - rows;
        vec3 voice = swarmBand(lane);
        float seed = hash12(vec2(id) + fx.z * 32.0);
        float offset = hash12(vec2(id) + 18.54) - 0.5;
        float led = 0.18 + 0.64 * (float(lane) / 23.0) + 0.30 * offset;
        float stepTime = min(tm.y, 0.05) * grainSpeed(voice);
        float life = old.w + stepTime;
        vec3 grain = old.xyz;
        if (aim.z > 0.5) {
            life = GRAIN_LIFE * hash12(vec2(id) + 33.25);
            grain = swarmSource(led, stream, life);
            grain.z += life * grainLaunch(float(lane), seed);
            grain.xy += (vec2(seed, hash12(vec2(id) + 7.19)) - 0.5) * 0.29 * life;
        } else {
            if (life >= GRAIN_LIFE) {
                life -= GRAIN_LIFE;
                int parent = swarmParent(id.x, lane, rows);
                grain = texelFetch(previousState, ivec2(int(led * (grid.x - 1.0)), parent), 0).xyz;
                stepTime = life;
            }
            grain += stepTime * grainVelocity(grain, lane, seed, voice);
        }
        fragColor = vec4(grain, life);
        return;
    }
    float dt = min(tm.y, 0.05) * motionRate() * (0.51 + 0.65 * song.x + 0.29 * audio.x + 0.28 * accents.x);
    float age = old.w + dt;
    vec3 p = old.xyz;
    if (aim.z > 0.5) {
        // Pre-roll the cloud on first show and after a seek. The visible
        // density stays constant as filaments expire and new ones enter.
        age = SWARM_LIFE * ((float(id.y) + 0.5) / float(rows));
        p = swarmSource(u, stream, age);
        float h = age / 16.0;
        for (int j = 0; j < 16; ++j) {
            vec3 k = swarmCurrent(p);
            p += h * swarmCurrent(p + 0.5 * h * k);
        }
    } else {
        if (age >= SWARM_LIFE) {
            age -= SWARM_LIFE;
            p = swarmSource(u, stream, age);
            dt = age;
        }
        vec3 k = swarmCurrent(p);
        p += dt * swarmCurrent(p + 0.5 * dt * k);
    }
    fragColor = vec4(p, age);
}
