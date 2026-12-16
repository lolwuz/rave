"""Audio-reactive LED effects rendered on the PC.

Every effect renders an (N, 3) float array in 0..1 from the current Features
and a Palette. `energy` (0 calm .. 1 intense) lets the director match effects
to the music; `strobe` marks effects that flash hard (can be disabled).
The strip is treated as mirrored around its centre where that looks best:
bass at the middle, highs towards the ends.
"""
from __future__ import annotations

import math
import zlib

import numpy as np

from .analysis import Features
from .palettes import CHROMA_COLORS, PALETTES, Palette

RNG = np.random.default_rng()


def gauss(x: np.ndarray, mu: float, sigma: float) -> np.ndarray:
    return np.exp(-0.5 * ((x - mu) / max(sigma, 1e-3)) ** 2)


def ease_out(p: float) -> float:
    """Fast start, soft landing: motion that 'kicks' on the beat and settles before the next."""
    return 1.0 - (1.0 - p) ** 3


def build_progress(f: Features) -> float:
    """The tension of a build. On a map, land at the end of *this* part. Live, keep some
    headroom even after four bars so a longer roll still has somewhere to go."""
    if f.section != "build":
        return 0.0
    age = max(0.0, f.section_age)
    if f.learned:
        left = f.part_left if f.part_left >= 0 else f.drop_in
        if left >= 0:
            return age / max(0.001, age + left)
    period = f.beat_period if f.beat_locked else 0.5
    return 1.0 - math.exp(-age / (8 * period))


_NOISE = np.random.default_rng(7).random((256, 256)).astype(np.float32)


def noise(x, y) -> np.ndarray:
    """Smooth 2-D value noise, 0..1 (x along the strip, y usually time)."""
    x, y = np.broadcast_arrays(np.asarray(x, np.float32), np.asarray(y, np.float32))
    xi, yi = np.floor(x).astype(int), np.floor(y).astype(int)
    fx, fy = x - xi, y - yi
    sx, sy = fx * fx * (3 - 2 * fx), fy * fy * (3 - 2 * fy)
    x0, x1, y0, y1 = xi & 255, (xi + 1) & 255, yi & 255, (yi + 1) & 255
    a, b, c, d = _NOISE[x0, y0], _NOISE[x1, y0], _NOISE[x0, y1], _NOISE[x1, y1]
    return (a + (b - a) * sx) * (1 - sy) + (c + (d - c) * sx) * sy


def fbm(x, y) -> np.ndarray:
    """Three octaves of noise, stretched to use most of 0..1: organic drift that never
    visibly repeats (unlike a sum of sines)."""
    x, y = np.asarray(x, np.float32), np.asarray(y, np.float32)
    v = (noise(x, y) + 0.5 * noise(x * 2 + 17.3, y * 2 + 31.7) + 0.25 * noise(x * 4 + 59.1, y * 4 + 7.9)) / 1.75
    return np.clip((v - 0.5) * 2.0 + 0.5, 0.0, 1.0)


class Effect:
    name = "Effect"
    energy = 0.5
    strobe = False
    description = ""
    release = 0.0          # lamp afterglow (s): light falls off smoothly instead of snapping off
    kind = "wash"          # wash (fills the strip) | motion (beams, movers) | accent (sparse hits)

    def __init__(self, n: int):
        self.n = n
        self.x = np.arange(n, dtype=np.float32)            # pixel index
        self.u = (self.x + 0.5) / n                         # 0..1 along strip
        self.d = np.abs(self.u - 0.5) * 2                   # 0 centre .. 1 ends
        self.px = 1.0 / n                                   # one LED in u units
        self.t = 0.0
        self.bars = 0                                       # real bar count (from the downbeats)
        self.swell = 0.0                                    # rises on every "1", fades over the bar
        self.beat_pos = 0.0                                 # continuous beat clock
        self.bar_beat = 0
        self.ts = 1.0                                       # tempo scale: 1 at 120 BPM, <1 faster
        self.rot = 0                                        # colour-role rotation (steps on long parts)
        self.pan = 0.0                                      # stereo balance right now (-1 left .. 1 right)
        self.seed = int(RNG.integers(1 << 30))
        self._cue_id = zlib.crc32(self.name.encode())
        self._pattern_bar = 0
        self._prev = None
        self.setup()

    def setup(self):
        pass

    def render(self, f: Features, dt: float, pal: Palette, ctx: dict) -> np.ndarray:
        self.t += dt
        self.beat_pos = f.beat_count + f.beat_phase
        self.bar_beat = f.bar_beat
        self.ts = float(np.clip(f.beat_period / 0.5, 0.6, 1.6)) if f.beat_conf >= 0.2 else 1.0
        self.rot = int(ctx.get("rot", 0))
        self.pan = float(ctx.get("pan", 0.0))
        if f.downbeat and f.beat_locked and not f.silent:
            self.bars += 1
            self.swell = 1.0
        # A returning chorus repeats its chase even when another effect played between
        # visits. Standalone effects still have their own clock and random seed.
        self._pattern_bar = ctx.get("bar", max(0, self.bars - 1))
        if "seed" in ctx:
            self.seed = ctx["seed"] ^ self._cue_id
        self.swell *= math.exp(-dt / max(0.4, 2.5 * f.beat_period))
        out = self.draw(f, dt, pal, ctx)
        if self.release > 0:
            out = np.asarray(out, np.float32)
            if self._prev is not None and self._prev.shape == out.shape:
                out = np.maximum(out, self._prev * math.exp(-dt / self.release))
            self._prev = out
        return out

    def fall(self, dt: float, tau: float) -> float:
        """Decay factor for a flash that should last `tau` seconds at 120 BPM: shorter in
        fast songs, longer in slow ones, so a hit always fills the same part of the beat."""
        return math.exp(-dt / (tau * self.ts))

    def role(self, pal: Palette, i: int) -> np.ndarray:
        """The palette's key (0), fill (1) or accent (2) colour; long parts rotate them."""
        return pal.roles[(i + self.rot) % 3]

    def pattern(self, salt: int = 0) -> np.random.Generator:
        """Random numbers for this beat of the phrase. The same beat of bar 1 and bar 5 gets
        the same numbers, and every 8 bars a new set starts: positions and colours repeat
        like a programmed chase instead of being rolled anew on every hit."""
        bar = self._pattern_bar
        return np.random.default_rng((self.seed, bar // 8, bar % 4, self.bar_beat, salt))

    def scatter(self, k: int = 1) -> np.ndarray:
        """k random positions (0..1) that lean to the side the sound is on."""
        pos = RNG.random(k)
        if abs(self.pan) > 0.15:
            lean = RNG.random(k) < 0.8 * abs(self.pan)
            side = 0.5 + 0.5 * RNG.random(k) if self.pan > 0 else 0.5 * RNG.random(k)
            pos = np.where(lean, side, pos)
        return pos

    def punch(self, rate: float = 1.0) -> float:
        """Beat clock with an eased step per beat: patterns jump forward on the beat."""
        b = self.beat_pos * rate
        return math.floor(b) + ease_out(b - math.floor(b))

    def bar_position(self, f: Features, ctx: dict) -> float:
        """Bars into this cue. Returning parts repeat their moves from the first
        bar line even if beat zero was a pickup. Drift slowly without a pulse."""
        if not f.beat_locked:
            return self.t / 3.5
        if "bar" not in ctx:
            return self.beat_pos / 4
        return self._pattern_bar + (f.bar_beat + f.beat_phase) / ctx.get("meter", 4)

    def dot(self, pos, width_leds: float = 1.0) -> np.ndarray:
        """A soft dot at `pos` (0..1) at least ~1 LED wide, so it glides between LEDs
        instead of stepping."""
        return gauss(self.u, pos, max(0.8, width_leds) * self.px)

    def splat(self, out: np.ndarray, pos: np.ndarray, cols: np.ndarray):
        """Draw point particles anti-aliased: each one is shared between its two nearest
        LEDs by distance, so moving sparks glide."""
        x = np.asarray(pos) * self.n - 0.5
        i0 = np.floor(x).astype(int)
        w1 = (x - i0)[:, None]
        for i, w in ((i0, 1.0 - w1), (i0 + 1, w1)):
            ok = (i >= 0) & (i < self.n)
            if ok.any():
                np.maximum.at(out, i[ok], cols[ok] * w[ok])
        return out

    def draw(self, f, dt, pal, ctx):  # pragma: no cover
        raise NotImplementedError


# ---------------------------------------------------------------------------
class Spectrum(Effect):
    name = "Spectrum"
    energy = 0.6
    description = "Mirrored spectrum: bass in the middle, treble at the ends"

    def setup(self):
        self.level = np.zeros(self.n, np.float32)

    def draw(self, f, dt, pal, ctx):
        nb = len(f.bands)
        pos = self.d * (nb - 1)
        lv = np.interp(pos, np.arange(nb), f.bands)
        self.level = np.maximum(lv, self.level * math.exp(-dt / 0.12))
        col = pal(self.d * 0.7 + ctx["shift"])
        out = col * (self.level[:, None] ** 1.3)
        top = np.clip((self.level - 0.85) / 0.15, 0, 1)[:, None]   # white-hot peaks
        return out * (1 - top * 0.5) + top * 0.5


class SpectrumBars(Effect):
    name = "Spectrum Flow"
    energy = 0.55
    description = "Full-width spectrum, colours drifting with the beat"

    def draw(self, f, dt, pal, ctx):
        nb = len(f.bands)
        lv = np.interp(self.u * (nb - 1), np.arange(nb), f.bands)
        col = pal(self.u * 0.5 + f.beat_count * 0.03 + ctx["shift"])
        return col * (0.04 + lv[:, None] ** 1.4)


class Waterfall(Effect):
    name = "Waterfall"
    energy = 0.5
    description = "Sound flows outward from the centre, coloured by pitch"

    def setup(self):
        self.half = (self.n + 1) // 2
        self.buf = np.zeros((self.half, 3), np.float32)
        self.acc = 0.0

    def draw(self, f, dt, pal, ctx):
        speed = 30.0 * ctx["speed"] * (f.bpm / 120.0)
        self.acc += speed * dt
        steps = int(self.acc)
        self.acc -= steps
        nb = len(f.bands)
        dom = float(np.argmax(f.bands)) / (nb - 1) if f.bands.max() > 0.05 else 0.0
        b = 0.08 + 0.3 * f.volume ** 1.5 + (0.6 + 0.4 * f.kick_strength if f.kick else 0.0)
        new = pal(dom * 0.8 + ctx["shift"]) * min(1.0, b)
        for _ in range(min(steps, self.half)):
            self.buf = np.roll(self.buf, 1, axis=0)
            self.buf[0] = new
        self.buf *= math.exp(-dt / 2.0)
        half = self.buf
        left = half[::-1]
        out = np.concatenate([left, half])[: self.n] if self.n % 2 == 0 else np.concatenate([left, half[1:]])
        return out


class VUCenter(Effect):
    name = "VU Meter"
    energy = 0.6
    description = "Level meter from the centre with falling peak dots"

    def setup(self):
        self.level = 0.0
        self.peak = 0.0
        self.peak_v = 0.0
        self.flash = 0.0

    def draw(self, f, dt, pal, ctx):
        target = min(1.0, f.volume * 1.05)
        self.level = target if target > self.level else self.level * math.exp(-dt / 0.15)
        if self.level >= self.peak:
            self.peak, self.peak_v = self.level, 0.0
        else:
            self.peak_v += 1.8 * dt
            self.peak = max(self.level, self.peak - self.peak_v * dt)
        if f.pulse:
            self.flash = 1.0
        self.flash *= self.fall(dt, 0.12)
        edge = np.clip((self.level - self.d) * self.n * 0.5, 0, 1)
        col = pal(self.d * 0.6 + ctx["shift"])
        out = col * edge[:, None] * (0.75 + 0.25 * self.flash)
        pk = gauss(self.d, self.peak, 1.2 / self.n)[:, None]
        return np.maximum(out, pk * np.array([1, 1, 1], np.float32) * 0.9)


class BeatPulse(Effect):
    name = "Beat Pulse"
    energy = 0.8
    description = "The whole strip pulses on every beat, next colour each time"

    def setup(self):
        self.flash = 0.0
        self.ci = 0.0

    def draw(self, f, dt, pal, ctx):
        if f.pulse:
            self.flash = 1.0 if f.downbeat else 0.75
            self.ci += 1
        self.flash *= math.exp(-dt / max(0.06, f.beat_period * 0.35))
        col = pal.swatch((self.ci + self.d * 0.3) * pal.step + ctx["shift"])
        shape = 1.0 - 0.35 * self.d                      # brighter centre
        base = 0.015 + 0.08 * f.bass ** 2
        return col * (base + 0.92 * self.flash ** 1.5) * shape[:, None]


class Ripples(Effect):
    name = "Ripples"
    energy = 0.75
    description = "Kicks send waves out from the centre"

    def setup(self):
        self.rip: list[list[float]] = []   # [radius, amp, colour t]

    def draw(self, f, dt, pal, ctx):
        if f.kick or (f.beat and f.beat_conf > 0.3 and not self.rip):
            self.rip.append([0.0, 0.5 + 0.5 * max(f.kick_strength, 0.5), self.pattern().random()])
        speed = 1.4 * ctx["speed"] * (f.bpm / 120.0)
        out = pal(self.d * 0.3 + ctx["shift"]) * (0.01 + 0.06 * f.bass ** 2)
        alive = []
        for r in self.rip:
            r[0] += speed * dt
            r[1] *= self.fall(dt, 0.6)
            if r[0] < 1.3 and r[1] > 0.02:
                ring = gauss(self.d, r[0], 0.06) + 0.35 * np.clip(1 - (r[0] - self.d) / 0.3, 0, 1) * (self.d < r[0])
                out = np.maximum(out, pal.swatch(r[2] + ctx["shift"])[None, :] * (ring * r[1])[:, None])
                alive.append(r)
        self.rip = alive[-8:]
        return out


class Fire(Effect):
    name = "Fire"
    energy = 0.7
    description = "Flames from both ends, height follows loudness, kicks throw sparks"

    def setup(self):
        self.half = (self.n + 1) // 2
        self.heat = np.zeros(self.half, np.float32)
        self.fire_pal = PALETTES["fire"]

    def draw(self, f, dt, pal, ctx):
        h = self.heat
        cooling = (0.9 - 0.7 * f.volume) * 18.0 / self.half
        h -= RNG.random(self.half).astype(np.float32) * cooling * 60 * dt
        np.clip(h, 0, 1, out=h)
        h[2:] = (h[1:-1] + 2 * h[:-2]) / 3.0
        if RNG.random() < 0.3 + 0.7 * f.volume:
            i = RNG.integers(0, 4)
            h[i] = min(1.0, h[i] + 0.4 + 0.6 * RNG.random() * f.volume)
        if f.kick:
            h[:6] = np.minimum(1.0, h[:6] + 0.5 * f.kick_strength + 0.3)
        use = self.fire_pal if ctx.get("fire_native", True) else pal
        col = use(np.clip(h, 0, 0.999) * (0.999 if use is self.fire_pal else 0.6))
        col = col * np.clip(h * 1.3, 0, 1)[:, None]
        out = np.concatenate([col, col[::-1]])
        return out[: self.n] if self.n % 2 == 0 else np.concatenate([col, col[-2::-1]])


class Sparkle(Effect):
    name = "Sparkle"
    energy = 0.5
    description = "Hi-hats and onsets light glittering pixels over a bass glow"

    def setup(self):
        self.b = np.zeros(self.n, np.float32)
        self.c = np.zeros((self.n, 3), np.float32)

    def draw(self, f, dt, pal, ctx):
        k = 0
        if f.hihat:
            k += 2 + int(4 * f.treble)
        if f.onset:
            k += 1
        if f.kick:
            k += 3
        if k:
            i = np.minimum(self.n - 1, (self.scatter(k) * self.n).astype(int))
            self.b[i] = 1.0
            self.c[i] = pal.swatch(RNG.random(k) + ctx["shift"]) * 0.85 + 0.15
        self.b *= self.fall(dt, 0.18)
        glow = pal(self.u * 0.3 + self.t * 0.02 + ctx["shift"]) * (0.01 + 0.12 * f.bass ** 2)
        return np.maximum(glow, self.c * self.b[:, None])


class Comets(Effect):
    name = "Comets"
    energy = 0.8
    description = "Every beat fires a comet across the strip"

    def setup(self):
        self.com: list[list[float]] = []   # pos, dir, colour, amp
        self.side = 1

    def draw(self, f, dt, pal, ctx):
        if f.pulse:
            self.side *= -1
            start = -0.05 if self.side > 0 else 1.05
            self.com.append([start, self.side, self.pattern().random(), 0.6 + 0.4 * f.volume])
        span = max(0.25, f.beat_period * 1.6) / ctx["speed"]
        out = np.zeros((self.n, 3), np.float32)
        alive = []
        for c in self.com:
            c[0] += c[1] * dt / span
            if -0.3 < c[0] < 1.3:
                behind = (c[0] - self.u) * c[1]          # >0 behind the head
                tail = np.where(behind >= 0, np.exp(-behind / 0.12), 0) * (behind < 0.6)
                head = self.dot(c[0], 1.0)
                v = (tail * 0.8 + head) * c[3]
                col = pal.swatch(c[2] + ctx["shift"])
                out = np.maximum(out, col[None, :] * v[:, None] + head[:, None] * 0.4)
                alive.append(c)
        self.com = alive[-10:]
        return out


class Strobe(Effect):
    name = "Strobe"
    energy = 1.0
    strobe = True
    description = "White flashes on the beat, rolling in sixteenths on drops (can be disabled)"

    def setup(self):
        self.hold = 0.0
        self.ci = 0.0
        self.roll = 0            # sixteenth-note flashes still to come
        self.tick = -1

    def draw(self, f, dt, pal, ctx):
        # a drop (or a learned accent) starts a roll: the strobe rattles in sixteenths for
        # two beats (one beat for an accent) before it falls back to one flash per beat
        if f.drop:
            self.roll = 8
        elif f.accent:
            self.roll = max(self.roll, 4)
        tick = int(self.beat_pos * 4)
        rolled = False
        if tick != self.tick:
            self.tick = tick
            if self.roll > 0 and not f.silent and f.beat_period >= 0.3:    # 16ths stay under 14 Hz
                self.roll -= 1
                rolled = True
        if rolled or f.drop or (f.pulse and (f.downbeat or f.intensity > 0.62 or not f.beat_locked)):
            self.hold = 0.035
            self.ci += 0.25
        self.flash = 1.0 if self.hold > 0 else 0.0
        self.hold -= dt
        base = pal(self.ci + self.u * 0.2 + ctx["shift"]) * (0.02 + 0.1 * f.bass ** 2)
        w = np.ones((self.n, 3), np.float32) * self.flash
        return np.maximum(base, w)


class Aurora(Effect):
    name = "Aurora"
    energy = 0.15
    description = "Slow flowing colour curtains that breathe with the music"

    def setup(self):
        self.p = RNG.random(3) * 10
        self.lvl = 0.3

    def draw(self, f, dt, pal, ctx):
        sp = (0.15 + 0.5 * f.intensity) * ctx["speed"]
        self.p += dt * sp * np.array([0.7, -0.45, 0.25])
        u = self.u
        v = fbm(u * 2.2 + self.p[0] * 0.5, self.p[2] * 0.6)             # drifting colour curtains
        self.lvl += ((0.25 + 0.75 * f.volume) - self.lvl) * min(1, dt * 1.5)
        bright = (0.3 + 0.7 * fbm(u * 3.5 + self.p[1] * 0.7, self.p[0] * 0.4 + 40.0)) * self.lvl
        bright = bright * (0.85 + 0.15 * self.swell)
        return pal(v * 0.6 + self.t * 0.01 + ctx["shift"]) * bright[:, None]


class Waves(Effect):
    name = "Waves"
    energy = 0.45
    description = "Sine waves that travel exactly one wavelength per beat"

    def setup(self):
        self.amp = 0.3

    def draw(self, f, dt, pal, ctx):
        self.amp += ((0.3 + 0.7 * max(f.bass, f.volume)) - self.amp) * min(1, dt * 6)
        ph = (0.5 * self.beat_pos + 0.5 * self.punch()) * ctx["speed"]
        w = (np.sin(2 * np.pi * (self.d * 1.5 - ph)) * 0.5 + 0.5) ** 2
        col = pal(self.d * 0.4 + ph * 0.05 + ctx["shift"])
        return col * (0.012 + w * self.amp)[:, None]


class Bounce(Effect):
    name = "Bounce"
    energy = 0.6
    description = "Bass, mid and treble balls kicked outward from the centre by the music"
    release = 0.12

    def setup(self):
        self.h = np.zeros(3)
        self.v = np.zeros(3)

    def draw(self, f, dt, pal, ctx):
        lv = np.array([f.bass, f.mid, f.treble])
        hit = np.array([f.kick, f.snare or f.onset, f.hihat])
        g = 5.0 * max(0.7, f.bpm / 120.0)                  # snappier falls at faster tempos
        self.v -= g * dt
        self.h += self.v * dt
        for i in range(3):
            if self.h[i] <= 0:
                self.h[i] = 0
                self.v[i] = 0
            if self.h[i] >= 0.92:                          # the ends are a ceiling
                self.h[i], self.v[i] = 0.92, min(0.0, self.v[i])
            # a hit launches a ball that is (nearly) down, higher when that band is loud
            if hit[i] and self.h[i] < 0.12:
                top = 0.2 + 0.65 * lv[i] ** 1.5
                self.v[i] = max(self.v[i], math.sqrt(2 * g * top))
        out = pal(self.d * 0.2 + ctx["shift"]) * (0.01 + 0.04 * f.volume)
        for i in range(3):
            col = self.role(pal, i)                               # bass = key, mids = fill, highs = accent
            b = gauss(self.d, min(1, self.h[i]), 1.3 * 2 * self.px)
            out = np.maximum(out, col[None, :] * (b * (0.6 + 0.4 * lv[i]))[:, None])
        return out


class Notes(Effect):
    name = "Notes"
    energy = 0.3
    description = "Each note blooms where its pitch lives on the strip"

    def setup(self):
        self.blobs: list[list[float]] = []   # pos, amp, pc

    def draw(self, f, dt, pal, ctx):
        if f.onset and f.chroma.max() > 0:
            order = np.argsort(-f.chroma)[:2]
            for j, pc in enumerate(order):
                pos = ((pc * 7) % 12 + 0.5) / 12.0
                pos = (pos + RNG.normal(0, 0.03)) % 1.0
                self.blobs.append([pos, (0.9 if j == 0 else 0.5) * (0.5 + 0.5 * f.volume), int(pc)])
        out = np.zeros((self.n, 3), np.float32)
        hv = (f.chroma[:, None] * CHROMA_COLORS).sum(0) / (f.chroma.sum() + 1e-6)
        out += hv[None, :] * 0.06 * (0.3 + f.volume)
        alive = []
        for b in self.blobs:
            b[1] *= math.exp(-dt / 0.9)
            if b[1] > 0.02:
                col = 0.6 * CHROMA_COLORS[b[2]] + 0.4 * pal(b[0] + ctx["shift"])
                out = np.maximum(out, col[None, :] * (gauss(self.u, b[0], 0.035) * b[1])[:, None])
                alive.append(b)
        self.blobs = alive[-24:]
        return out


class Harmony(Effect):
    name = "Harmony"
    energy = 0.2
    description = "Colours follow the chords: the main notes blend across the strip"

    def setup(self):
        self.cols = np.zeros((3, 3), np.float32)
        self.lvl = 0.2

    def draw(self, f, dt, pal, ctx):
        order = np.argsort(-f.chroma)[:3]
        target = np.stack([0.7 * CHROMA_COLORS[pc] + 0.3 * pal(i / 3 + ctx["shift"]) for i, pc in enumerate(order)])
        self.cols += (target - self.cols) * min(1, dt * 1.2)
        self.lvl += ((0.2 + 0.8 * f.volume) - self.lvl) * min(1, dt * 3)
        # gradient: colour 0 in the centre, 1 and 2 towards the ends, gently moving
        sway = 0.15 * math.sin(self.t * 0.4)
        a = np.clip(self.d + sway, 0, 1)[:, None]
        left = self.u[:, None] < 0.5
        edge = np.where(left, self.cols[1], self.cols[2])
        out = self.cols[0] * (1 - a) + edge * a
        breath = 0.82 + 0.18 * self.swell
        return out * self.lvl * breath


class Lightning(Effect):
    name = "Lightning"
    energy = 0.9
    description = "Snares strike lightning over smouldering embers"
    release = 0.04

    def setup(self):
        self.bolts: list[list[float]] = []   # start, length, amp
        self.ember = RNG.random(self.n).astype(np.float32)
        self.kick = 0.0

    def draw(self, f, dt, pal, ctx):
        self.ember += (RNG.random(self.n).astype(np.float32) - self.ember) * min(1, dt * 3)
        if f.kick:
            self.kick = 1.0
        self.kick *= self.fall(dt, 0.15)
        base_col = pal(0.15 + ctx["shift"] * 0.2)
        out = base_col[None, :] * (self.ember * (0.015 + 0.12 * f.bass ** 2) + 0.22 * self.kick)[:, None]
        if f.snare or (f.onset and f.onset_strength > 0.8):
            ln = RNG.integers(4, max(6, self.n // 3))
            st = RNG.integers(0, max(1, self.n - ln))
            self.bolts.append([st, ln, 1.0])
        alive = []
        for b in self.bolts:
            b[2] *= math.exp(-dt / 0.07)
            if b[2] > 0.03:
                seg = (self.x >= b[0]) & (self.x < b[0] + b[1])
                flick = b[2] * (0.6 + 0.4 * RNG.random())
                col = np.array([0.85, 0.9, 1.0], np.float32)
                out[seg] = np.maximum(out[seg], col * flick)
                alive.append(b)
        self.bolts = alive[-6:]
        return out


class Scanner(Effect):
    name = "Scanner"
    energy = 0.65
    description = "A light sweeps end to end, one sweep per beat"

    def setup(self):
        self.trail = np.zeros((self.n, 3), np.float32)

    def draw(self, f, dt, pal, ctx):
        ph = f.beat_count + f.beat_phase
        tri = ph % 2.0
        pos = tri if tri <= 1 else 2 - tri
        pos = 0.03 + 0.94 * (pos * pos * (3 - 2 * pos))   # ease in/out
        self.trail *= self.fall(dt, 0.18)
        if f.pulse:
            self.flare = 1.0
        self.flare = getattr(self, "flare", 0.0) * self.fall(dt, 0.12)
        col = pal.swatch(self.bars * pal.step + ctx["shift"])
        head = gauss(self.u, pos, 0.025)[:, None]
        amp = min(1.0, 0.5 + 0.3 * f.volume + 0.4 * self.flare)
        self.trail = np.maximum(self.trail, col[None, :] * head * amp)
        return np.maximum(self.trail, head * 0.35 * amp)


class Blocks(Effect):
    name = "Blocks"
    energy = 0.85
    description = "The strip is cut into blocks that light up on the beat"

    def setup(self):
        self.nblk = 6 if self.n >= 30 else 3
        self.blk = (self.x * self.nblk / self.n).astype(int)
        self.amp = np.zeros(self.nblk, np.float32)
        self.col = np.zeros((self.nblk, 3), np.float32)

    def draw(self, f, dt, pal, ctx):
        if f.pulse:
            k = 1 + (f.volume > 0.6) + (f.section == "drop")
            rng = self.pattern()                         # the same blocks on the same beat of the phrase
            for b in rng.permutation(self.nblk)[: int(k)]:
                self.amp[b] = 1.0
                self.col[b] = pal.swatch(rng.random() + ctx["shift"])
            if f.downbeat:
                self.amp = np.maximum(self.amp, 0.35)
        self.amp *= math.exp(-dt / max(0.1, f.beat_period * 0.6))
        gap = ((self.x * self.nblk / self.n) % 1.0)
        mask = ((gap > 0.06) & (gap < 0.94)).astype(np.float32)
        return self.col[self.blk] * (self.amp[self.blk] * mask)[:, None]


class BassBloom(Effect):
    name = "Bass Bloom"
    energy = 0.6
    description = "The bass blooms from the centre, treble glitters at the edges"

    def setup(self):
        self.w = 0.0
        self.spark = np.zeros(self.n, np.float32)

    def draw(self, f, dt, pal, ctx):
        target = 0.1 + 0.9 * f.bass ** 1.2
        self.w = target if target > self.w else self.w + (target - self.w) * min(1, dt * 5)
        core = np.clip(1 - self.d / max(0.05, self.w), 0, 1) ** 0.7
        out = pal(0.1 + 0.3 * self.d + ctx["shift"]) * core[:, None] * (0.5 + 0.5 * f.bass)
        if f.hihat or f.treble > 0.6:
            edge = np.where(self.d > 0.6)[0]
            if len(edge):
                for i in RNG.choice(edge, size=min(3, len(edge)), replace=False):
                    self.spark[i] = 1.0
        self.spark *= math.exp(-dt / 0.12)
        out = np.maximum(out, pal(0.7 + ctx["shift"])[None, :] * self.spark[:, None])
        return out + pal(0.5 + ctx["shift"])[None, :] * 0.06 * f.mid


class Rain(Effect):
    name = "Rain"
    energy = 0.3
    description = "Hi-hats drop raindrops that slide and fade"

    def setup(self):
        self.drops: list[list[float]] = []   # pos, vel, amp, colour

    def draw(self, f, dt, pal, ctx):
        if f.hihat or (f.onset and RNG.random() < 0.5):
            self.drops.append([float(self.scatter()[0]), RNG.choice([-1, 1]) * (0.05 + 0.1 * RNG.random()),
                               0.6 + 0.4 * f.volume, RNG.random()])
        out = pal(self.u * 0.2 + 0.6 + ctx["shift"]) * (0.01 + 0.06 * f.bass ** 2)
        alive = []
        for d in self.drops:
            d[0] += d[1] * dt * ctx["speed"]
            d[2] *= math.exp(-dt / 0.8)
            if d[2] > 0.03 and 0 <= d[0] <= 1:
                out = np.maximum(out, pal.swatch(d[3] + ctx["shift"])[None, :] * (self.dot(d[0]) * d[2])[:, None])
                alive.append(d)
        self.drops = alive[-30:]
        return out


class Plasma(Effect):
    name = "Plasma"
    energy = 0.5
    description = "Swirling plasma that speeds up with the energy"

    def setup(self):
        self.p = 0.0
        self.boost = 0.0

    def draw(self, f, dt, pal, ctx):
        self.p += dt * (0.3 + 1.2 * f.intensity) * (f.bpm / 120) * ctx["speed"]
        if f.kick:
            self.boost = 1.0
        self.boost *= self.fall(dt, 0.2)
        v = fbm(self.u * 3.0 + self.p * 0.35, self.p * 0.5) * 1.5      # swirls through the whole palette
        lvl = 0.25 + 0.45 * f.volume + 0.25 * self.boost + 0.12 * self.swell
        return pal(v + ctx["shift"]) * min(1.0, lvl)


class Riser(Effect):
    name = "Riser"
    energy = 0.7
    description = "Twin fronts of light close in, chased by a beat-synced snare roll"

    def setup(self):
        self.roll = 0.0

    def draw(self, f, dt, pal, ctx):
        prog = 0.5
        if f.section == "build":
            prog = ctx["build"] if "build" in ctx else build_progress(f)
        edge = 0.94 * (1 - prog)
        fill = np.clip((self.d - edge) * 9 + 0.45, 0, 1)
        core = gauss(self.d, edge, max(1.7 * self.px, 0.045 - 0.023 * prog))
        # Accelerate the moving highlights, keeping the body of light continuous. Crossfade
        # divisions rather than jumping a pattern in the middle of a beat.
        phase = self.d * 3.0 + (self.beat_pos if f.beat_locked else self.t * 0.7)
        rolls = np.cos(2 * np.pi * phase) * 0.5 + 0.5
        for sub, start in ((2, 0.3), (4, 0.7)):
            blend = min(1.0, max(0.0, (prog - start) * 7))
            if blend and f.beat_locked and (sub == 2 or f.beat_period >= 0.32):
                rolls += blend * (0.5 + 0.5 * np.cos(2 * np.pi * phase * sub) - rolls)
        # A real snare snaps the leading edges into focus, even on a triplet or
        # an accelerating fill between the regular divisions above.
        self.roll *= self.fall(dt, 0.11)
        if f.snare or f.hihat:
            self.roll = max(self.roll, 1.0 if f.snare else 0.4)
        level = (0.32 + 0.35 * f.volume + 0.2 * prog) * (0.50 + 0.50 * rolls ** 2)
        col = pal(ctx["shift"] + 0.32 * self.d + 0.22 * prog)
        tip = self.role(pal, 2) * (0.9 - 0.3 * prog) + (0.1 + 0.3 * prog)
        rim = core * (0.48 + 0.32 * prog + 0.20 * self.roll)
        return np.maximum(col * (fill * level)[:, None], tip * rim[:, None])


class TheaterChase(Effect):
    name = "Chase"
    energy = 0.55
    description = "Marquee dots that step on every quarter beat"

    def draw(self, f, dt, pal, ctx):
        step = int((f.beat_count + f.beat_phase) * 4)
        on = ((self.x.astype(int) + step) % 4 == 0).astype(np.float32)
        col = pal(self.bars * 0.21 + self.u * 0.2 + ctx["shift"])
        return col * (on * (0.35 + 0.65 * f.volume) + 0.008)[:, None]


class IdleGlow(Effect):
    name = "Idle Glow"
    energy = 0.0
    description = "Very dim, slowly breathing colour (for silence)"

    def draw(self, f, dt, pal, ctx):
        b = 0.09 + 0.03 * math.sin(self.t * 0.6)        # stays above the LEDs' first step while it breathes
        v = fbm(self.u * 1.5 + self.t * 0.02, self.t * 0.05)
        return pal(v * 0.4 + self.t * 0.01 + ctx["shift"]) * b       # even brightness: it sits near the LEDs' first step


# --------------------------------------------------------------------------- concert set
class Spotlights(Effect):
    name = "Spotlights"
    energy = 0.55
    description = "Moving-head spots sweep across and swing with the bar"

    def setup(self):
        self.positions = [0.2, 0.5, 0.8]
        self.flash = 0.0

    def draw(self, f, dt, pal, ctx):
        if f.pulse:
            self.flash = 1.0
        self.flash *= self.fall(dt, 0.15)
        bar = self.bar_position(f, ctx) * ctx["speed"]
        # One pair follows the bass, the third follows the middle register.
        # Their paths meet again at the head of every four-bar phrase.
        angle = math.pi * (bar + (self.seed % 8) * 0.25)
        reach = 0.29 + 0.12 * ctx.get("open", 1.0)
        sweep = reach * math.sin(angle)
        lead = 0.33 * math.cos(angle / 2)
        targets = (0.5 - sweep, 0.5 + sweep, 0.5 + lead)
        out = pal(self.u * 0.2 + ctx["shift"]) * 0.025
        follow = 1 - math.exp(-dt / (0.08 * self.ts))
        for i, target in enumerate(targets):
            self.positions[i] += (target - self.positions[i]) * follow
            width = 0.045 + 0.025 * (f.mid if i == 2 else f.bass)
            beam = gauss(self.u, self.positions[i], max(self.px, width))
            amp = 0.38 + 0.27 * f.volume + (0.35 * f.mid if i == 2 else 0.30 * self.flash)
            out += (1 - out) * self.role(pal, i) * (beam * amp)[:, None]
        return out


class Lasers(Effect):
    name = "Lasers"
    energy = 0.8
    description = "Thin laser lines fan out from the centre on every beat"

    def setup(self):
        self.lines: list[list[float]] = []   # offset, vel, amp, colour

    def draw(self, f, dt, pal, ctx):
        if f.pulse:
            k = 3 + int(3 * f.volume)
            rng = self.pattern()                         # the fan repeats with the phrase
            spacing = 0.04 + 0.05 * rng.random()
            c = rng.random()
            for j in range(1, k + 1):
                self.lines.append([j * spacing, 0.25 + 0.4 * f.intensity, 1.0, c])
        out = np.zeros((self.n, 3), np.float32)
        alive = []
        for ln in self.lines:
            ln[0] += ln[1] * dt * ctx["speed"]
            ln[2] *= self.fall(dt, 0.18)
            if ln[2] > 0.03 and ln[0] < 1.1:
                b = gauss(self.d, ln[0], 1.7 / self.n) * ln[2]
                out = np.maximum(out, pal.swatch(ln[3] + ctx["shift"])[None, :] * b[:, None])
                alive.append(ln)
        self.lines = alive[-40:]
        return out


class Pyro(Effect):
    name = "Pyro"
    energy = 0.95
    description = "Big hits and drops fire pyro bursts that spray outward"

    def setup(self):
        self.p = np.zeros((0, 5), np.float32)   # pos, vel, life, colour, heat
        self.flash = 0.0

    def _burst(self, at, k, power):
        pos = np.full(k, at)
        vel = RNG.normal(0, 0.45, k) * power
        life = 0.6 + 0.6 * RNG.random(k)
        col = RNG.random(k)
        heat = np.ones(k)
        self.p = np.vstack([self.p, np.stack([pos, vel, life, col, heat], 1)])[-160:]

    def draw(self, f, dt, pal, ctx):
        if f.drop:
            self.flash = 1.0
            for at in (0.5, 0.2, 0.8):
                self._burst(at, 26, 1.4)
        elif f.kick and (f.kick_strength > 0.75 or f.section == "drop"):
            self._burst(0.5 + self.pattern().normal(0, 0.15), 10, 0.9)
        elif f.downbeat and f.volume > 0.55:
            self._burst(0.5, 8, 0.7)
        self.flash *= math.exp(-dt / 0.12)
        out = np.ones((self.n, 3), np.float32) * self.flash * 0.8
        if len(self.p):
            p = self.p
            p[:, 0] += p[:, 1] * dt
            p[:, 1] *= math.exp(-dt / 0.5)
            p[:, 2] -= dt
            p[:, 4] *= math.exp(-dt / 0.25)
            p = p[(p[:, 2] > 0) & (p[:, 0] > -0.05) & (p[:, 0] < 1.05)]
            self.p = p
            amp = np.clip(p[:, 2], 0, 1)
            cols = pal.swatch(p[:, 3] + ctx["shift"]) * (1 - p[:, 4:5]) + p[:, 4:5]   # white-hot first
            self.splat(out, p[:, 0], cols * amp[:, None])
        return np.clip(out, 0, 1)


class Fireworks(Effect):
    name = "Fireworks"
    energy = 0.7
    description = "Rockets climb in from the ends and explode into colour"

    def setup(self):
        self.rockets: list[list[float]] = []   # start, target, colour, age, flight time
        self.sparks = np.zeros((0, 4), np.float32)   # pos, vel, life, colour
        self.aimed = -1.0

    def draw(self, f, dt, pal, ctx):
        # A prediction is relative to this frame. Only rockets already in flight
        # have travelled during dt.
        for r in self.rockets:
            r[3] += dt
        # snare_in always describes the *next* hit. A short roll or a cue that
        # just started can leave the current snare without an incoming rocket.
        covered = abs(self.t - self.aimed) <= 0.075
        target = self.t + f.snare_in
        predict = False
        fly = 0.0
        if f.snare and not covered:
            fly = 0.4 * self.ts
            if f.snare_in > 0:
                fly = min(fly, max(0.08, 0.6 * f.snare_in))
        elif 0.2 <= f.snare_in <= 0.55 * self.ts and abs(target - self.aimed) > 0.1:
            fly = f.snare_in
            predict = True
        elif not covered and f.snare_in <= 0 and f.beat and f.bar_beat % 2 == 0:
            fly = 0.4 * self.ts
        if fly and len(self.rockets) < 3:
            rng = self.pattern()                         # the same spots return with the phrase
            self.rockets.append([float(rng.integers(0, 2)), 0.25 + 0.5 * rng.random(), rng.random(), 0.0, fly])
            if predict:
                self.aimed = target
        out = np.zeros((self.n, 3), np.float32)
        keep = []
        for r in self.rockets:
            if r[3] >= r[4] - 1e-9:
                k = 18
                sp = np.stack([np.full(k, r[1]), RNG.normal(0, 0.35, k), 0.7 + 0.5 * RNG.random(k),
                               np.full(k, r[2])], 1)
                self.sparks = np.vstack([self.sparks, sp])[-200:]
            else:
                pos = r[0] + (r[1] - r[0]) * ease_out(r[3] / r[4])
                out = np.maximum(out, self.dot(pos)[:, None] * 0.8)
                keep.append(r)
        self.rockets = keep
        s = self.sparks
        if len(s):
            s[:, 0] += s[:, 1] * dt
            s[:, 1] *= math.exp(-dt / 0.35)
            s[:, 2] -= dt
            s = s[(s[:, 2] > 0) & (s[:, 0] >= 0) & (s[:, 0] < 1)]
            self.sparks = s
            tw = 0.75 + 0.25 * RNG.random(len(s))
            self.splat(out, s[:, 0], pal.swatch(s[:, 3] + ctx["shift"]) * (np.clip(s[:, 2], 0, 1) * tw)[:, None])
        return out


class Confetti(Effect):
    name = "Confetti"
    energy = 0.6
    description = "Colourful confetti, thicker when the music gets busier"

    def setup(self):
        self.img = np.zeros((self.n, 3), np.float32)
        self.acc = 0.0

    def draw(self, f, dt, pal, ctx):
        self.acc += dt * (4 + 40 * f.volume * f.intensity)
        k = int(self.acc) + (3 if f.kick else 0) + (2 if f.hihat else 0)
        self.acc -= int(self.acc)
        self.img *= math.exp(-dt / 0.45)
        if k:
            i = np.minimum(self.n - 1, (self.scatter(k) * self.n).astype(int))
            self.img[i] = np.maximum(self.img[i], pal.swatch(RNG.random(k)))
        return self.img


class Lighters(Effect):
    name = "Lighters"
    energy = 0.08
    description = "Ballad mode: a crowd of lighters and phone lights swaying"

    def setup(self):
        k = max(4, self.n // 6)
        self.pos = np.sort(RNG.random(k)).astype(np.float32)
        self.ph = RNG.random(k) * 6.28
        self.lvl = 0.3

    def draw(self, f, dt, pal, ctx):
        self.lvl += ((0.35 + 0.65 * f.volume) - self.lvl) * min(1, dt * 1.2)
        sway = 0.012 * np.sin(self.t * 0.9 + self.ph)
        warm = np.array([1.0, 0.62, 0.25], np.float32)
        out = np.zeros((self.n, 3), np.float32)
        for i, p in enumerate(self.pos):
            flick = 0.75 + 0.25 * math.sin(self.t * (7 + i) + self.ph[i]) * RNG.random()
            col = 0.7 * warm + 0.3 * pal(p + ctx["shift"])
            out = np.maximum(out, col[None, :] * (self.dot(p + sway[i], 1.1) * flick)[:, None])
        return out * self.lvl


class Heartbeat(Effect):
    name = "Heartbeat"
    energy = 0.55
    description = "A lub-dub double pulse from the centre on every beat"

    def draw(self, f, dt, pal, ctx):
        ph = f.beat_phase
        e1 = math.exp(-ph / 0.12)
        e2 = 0.75 * math.exp(-(ph - 0.25) / 0.12) if ph > 0.25 else 0.0
        env = max(e1, e2) if f.beat_conf > 0.15 else 0.3
        spread = 0.4 + 0.6 * env
        shape = np.clip(1 - self.d / spread, 0, 1)
        col = pal(f.beat_count * 0.05 + self.d * 0.2 + ctx["shift"])
        return col * (shape * (0.06 + 0.94 * env) * (0.6 + 0.4 * f.volume))[:, None]


class CodeRain(Effect):
    name = "Code Rain"
    energy = 0.5
    description = "Digital streaks pour in from both ends towards the centre"
    release = 0.04

    def setup(self):
        self.s: list[list[float]] = []   # d position (1 -> 0), speed, side, colour

    def draw(self, f, dt, pal, ctx):
        if f.hihat or f.onset or RNG.random() < dt * 3:
            self.s.append([1.0, 0.4 + 0.8 * RNG.random(), RNG.choice([-1, 1]), RNG.random() * 0.3])
        out = np.zeros((self.n, 3), np.float32)
        side = np.sign(self.u - 0.5)
        keep = []
        for st in self.s:
            st[0] -= st[1] * dt * (f.bpm / 120) * ctx["speed"]
            if st[0] > -0.1:
                behind = self.d - st[0]
                tail = np.where((behind >= 0) & (side == st[2]), np.exp(-behind / 0.08), 0)
                head = (np.abs(behind) < 1.0 / self.n) & (side == st[2])
                col = pal(st[3] + ctx["shift"])
                out = np.maximum(out, col[None, :] * tail[:, None] * 0.8)
                out[head] = np.maximum(out[head], col * 0.45 + 0.45)
                keep.append(st)
        self.s = keep[-24:]
        return out


class Glitch(Effect):
    name = "Glitch"
    energy = 0.85
    description = "Snares tear and shift the image, kicks jolt it"
    release = 0.05

    def setup(self):
        self.off = 0
        self.tears: list[list[float]] = []   # start, len, shift, life, mode

    def draw(self, f, dt, pal, ctx):
        if f.kick:
            self.off = int(RNG.integers(-self.n // 6, self.n // 6))
        if f.snare or (f.onset and RNG.random() < 0.4):
            ln = int(RNG.integers(3, max(4, self.n // 4)))
            self.tears.append([int(RNG.integers(0, self.n - ln)), ln, int(RNG.integers(-8, 8)), 0.15,
                               int(RNG.integers(0, 3))])
        base = pal((self.u * 2).round(1) * 0.5 + ctx["shift"] + self.bars * 0.125)
        img = np.roll(base, self.off, axis=0) * (0.12 + 0.6 * f.volume)
        keep = []
        for t in self.tears:
            t[3] -= dt
            if t[3] > 0:
                a, ln = t[0], t[1]
                seg = np.roll(img[a:a + ln], t[2], axis=0)
                if t[4] == 0:
                    seg = 1 - seg
                elif t[4] == 1:
                    seg = seg[:, ::-1]
                else:
                    seg = seg * 0
                img[a:a + ln] = seg
                keep.append(t)
        self.tears = keep
        return np.clip(img, 0, 1)


class Meteors(Effect):
    name = "Meteor Shower"
    energy = 0.7
    description = "A shower of meteors, denser and faster as the energy rises"

    def setup(self):
        self.m: list[list[float]] = []   # pos, vel, colour, decay
        self.img = np.zeros((self.n, 3), np.float32)

    def draw(self, f, dt, pal, ctx):
        if RNG.random() < dt * (1 + 8 * f.intensity * f.volume) or f.kick:
            d = RNG.choice([-1, 1])
            self.m.append([0.0 if d > 0 else 1.0, d * (0.5 + 1.0 * RNG.random() * (0.5 + f.intensity)),
                           RNG.random(), 0.05 + 0.2 * RNG.random()])
        self.img *= math.exp(-dt / 0.14)
        keep = []
        for m in self.m:
            m[0] += m[1] * dt * ctx["speed"]
            if 0 <= m[0] <= 1:
                self.splat(self.img, np.array([m[0]]), (pal.swatch(m[2] + ctx["shift"]) * 0.75 + 0.25)[None, :])
                keep.append(m)
        self.m = keep[-12:]
        return self.img


class Kaleidoscope(Effect):
    name = "Kaleidoscope"
    energy = 0.6
    description = "The spectrum mirrored into four turning segments"

    def setup(self):
        self.rot = 0.0

    def draw(self, f, dt, pal, ctx):
        if f.pulse:
            self.rot += 0.25
        seg = (self.u * 4) % 1.0
        tri = np.minimum(seg, 1 - seg) * 2           # 0 at segment edges -> 1 in middle
        nb = len(f.bands)
        lv = np.interp(tri * (nb - 1), np.arange(nb), f.bands)
        which = (self.u * 4).astype(int)
        col = pal(which * 0.25 + self.rot + tri * 0.2 + ctx["shift"])
        return col * (0.01 + lv[:, None] ** 1.3)


class StageWash(Effect):
    name = "Stage Wash"
    energy = 0.35
    description = "A full stage wash that changes colour on the bar line"

    def setup(self):
        self.c0 = self.c1 = 0.0
        self.mix = 1.0
        self.lvl = 0.4
        self.bump = 0.0

    def draw(self, f, dt, pal, ctx):
        if f.downbeat and f.beat_locked and (f.intensity > 0.55 or self._pattern_bar % 2 == 0):
            self.c0, self.c1 = self.c1, self.c1 + pal.step       # on to the palette's next colour
            self.mix = 0.0
        self.mix = min(1.0, self.mix + dt / max(0.3, f.beat_period))
        if f.kick:
            self.bump = 1.0
        self.bump *= self.fall(dt, 0.2)
        self.lvl += ((0.35 + 0.65 * f.volume) - self.lvl) * min(1, dt * 4)
        at = self.d * 0.15 * pal.step + ctx["shift"]
        col = pal.swatch(self.c1 + at)
        if self.mix < 1:
            # Alternating banks of lamps take the new colour across the stage.
            side = self.u if self._pattern_bar % 4 < 2 else 1 - self.u
            mix = np.clip(self.mix * 1.7 - 0.7 * side, 0, 1)[:, None]
            mix = mix * mix * (3 - 2 * mix)
            col = pal.swatch(self.c0 + at) * (1 - mix) + col * mix
        level = min(1.0, self.lvl + 0.12 * self.bump + 0.1 * self.swell)
        light = col * level * (1 - 0.25 * self.d)[:, None]
        pos = 0.5 + 0.41 * math.sin(math.pi / 2 * self.bar_position(f, ctx))
        vocal = gauss(self.u, pos, 0.15) * (0.22 * f.mid)
        return light + (1 - light) * self.role(pal, 1) * vocal[:, None]


class Duo(Effect):
    name = "Duo"
    energy = 0.65
    description = "Two colours split the strip and swap sides on the beat"

    def setup(self):
        self.swap = 0
        self.flash = 0.0

    def draw(self, f, dt, pal, ctx):
        if f.pulse:
            self.swap ^= 1
            self.flash = 1.0
        self.flash *= math.exp(-dt / max(0.08, f.beat_period * 0.5))
        segs = 2 if f.intensity < 0.6 else 4
        side = ((self.u * segs).astype(int) + self.swap) % 2
        a, b = self.role(pal, 0), self.role(pal, 1)
        col = np.where(side[:, None] == 0, a, b)
        return col * (0.1 + 0.9 * self.flash) * (0.5 + 0.5 * f.volume)


class Converge(Effect):
    name = "Converge"
    energy = 0.7
    description = "Lights race in from both ends and collide in the centre on the beat"

    def setup(self):
        self.burst = 0.0
        self.since_kick = 1.5

    def draw(self, f, dt, pal, ctx):
        if f.pulse or (f.kick and f.kick_strength > 0.65):
            self.burst = 1.0 if f.downbeat else 0.65 + 0.35 * f.kick_strength
        self.burst *= self.fall(dt, 0.15)
        col = pal.swatch((f.beat_count // 2) * pal.step + ctx["shift"])
        # A learned kick can be an off-beat pickup. Let the beam arrive with it. The next
        # pair enters from the wings softly, even if it has less than one beat to travel.
        pos = 1.0 - f.beat_phase
        self.since_kick = 0.0 if f.kick else self.since_kick + dt
        if f.learned:
            left = pos * f.beat_period
            if f.kick_in > 0:
                left = min(left, f.kick_in)
            elapsed = min(self.since_kick, f.beat_phase * f.beat_period)
            pos = left / max(0.001, elapsed + left)
        ahead = self.d - pos                        # >0: the trail towards the ends
        dot = gauss(self.d, pos, max(1.7 * self.px, 0.025)) + np.where(ahead > 0, np.exp(-ahead / 0.1) * 0.5, 0)
        dot = np.clip(dot, 0, 1) * (0.4 + 0.6 * f.volume) * (1.0 if f.beat_locked else 0.3)
        flash = np.clip(1 - self.d / (0.1 + 0.5 * (1 - self.burst)), 0, 1) * self.burst
        return np.maximum(col * dot[:, None], (0.8 * self.role(pal, 2) + 0.2) * flash[:, None])


class Tunnel(Effect):
    name = "Tunnel"
    energy = 0.6
    description = "Rings rush out from the centre, one per beat, like flying through a tunnel"

    def draw(self, f, dt, pal, ctx):
        ph = (f.beat_count + f.beat_phase) * ctx["speed"]
        v = self.d * 2.0 - ph
        ring = np.exp(-((v % 1.0)) * 5)
        idx = np.floor(v)
        col = pal.swatch(idx * pal.step + ctx["shift"])
        return col * (ring * (0.15 + 0.85 * f.volume) * (0.4 + 0.6 * self.d))[:, None]


class Twinkle(Effect):
    name = "Twinkle"
    energy = 0.15
    description = "Soft stars slowly fading in and out"

    def setup(self):
        self.ph = RNG.random(self.n) * 6.28
        self.sp = 0.3 + RNG.random(self.n)
        self.c = RNG.random(self.n)

    def draw(self, f, dt, pal, ctx):
        self.ph += dt * self.sp * (0.5 + f.intensity) * ctx["speed"]
        tw = np.clip(np.sin(self.ph), 0, 1) ** 4
        if f.onset:
            i = RNG.integers(0, self.n)
            self.ph[i] = math.pi / 2
        return pal.swatch(self.c + ctx["shift"]) * (tw * (0.25 + 0.75 * f.volume))[:, None]


class Candlelight(Effect):
    name = "Candlelight"
    energy = 0.1
    description = "Warm flickering candlelight, flaring a little on accents"

    def setup(self):
        self.fl = np.ones(self.n, np.float32) * 0.5
        self.flare = 0.0

    def draw(self, f, dt, pal, ctx):
        self.fl += (RNG.random(self.n).astype(np.float32) - self.fl) * min(1, dt * 4)
        sm = np.convolve(self.fl, np.ones(5) / 5, mode="same") ** 1.6
        if f.onset:
            self.flare = 0.6
        self.flare *= math.exp(-dt / 0.4)
        warm = np.array([1.0, 0.45, 0.12], np.float32)
        col = 0.65 * warm + 0.35 * pal(self.u * 0.2 + ctx["shift"])
        b = (0.12 + 0.75 * sm) * (0.35 + 0.65 * f.volume) + 0.2 * self.flare
        return col * b[:, None]


class LEDBars(Effect):
    name = "LED Bars"
    energy = 0.7
    description = "Three stage meters for bass, mids and highs in chunky blocks"

    def setup(self):
        self.peak = np.zeros(3)

    def draw(self, f, dt, pal, ctx):
        lv = np.array([f.bass, f.mid, f.treble]) ** 0.8
        self.peak = np.maximum(lv, self.peak - dt * 0.6)
        third = self.n / 3
        out = np.zeros((self.n, 3), np.float32)
        for k in range(3):
            lo = int(k * third)
            hi = int((k + 1) * third)
            m = hi - lo
            pos = (np.arange(m) + 0.5) / m
            if k == 1:   # centre meter grows both ways
                pos = np.abs(pos - 0.5) * 2
            elif k == 0:
                pos = 1 - pos
            block = ((np.arange(m) % 3) != 2).astype(np.float32)
            on = (pos <= lv[k]).astype(np.float32) * block
            col = pal(k / 3 + pos * 0.25 + ctx["shift"])
            seg = col * on[:, None]
            pk = np.abs(pos - self.peak[k]) < 1.5 / m
            seg[pk] = col[pk] * 0.5 + 0.45
            out[lo:hi] = seg
        return out


class StrobeBars(Effect):
    name = "Strobe Bars"
    energy = 0.9
    strobe = True
    description = "Alternating bars flick odd/even on the beat (eighth notes when it's intense)"

    def setup(self):
        self.parity = 0
        self.amp = 0.0
        self.last = -1

    def draw(self, f, dt, pal, ctx):
        # Keep the clock on eighths. Changing the subdivision on a level crossing can
        # otherwise fire extra flashes between beats.
        tick = int(self.beat_pos * 2)
        fire = (tick != self.last and (tick % 2 == 0 or f.intensity > 0.65)) if f.beat_locked else f.kick
        self.last = tick
        if fire and not f.silent:
            self.parity ^= 1
            self.amp = 1.0
        self.amp *= math.exp(-dt / 0.07)
        w = max(2, self.n // 12)
        bars = ((self.x.astype(int) // w) % 2 == self.parity).astype(np.float32)
        col = self.role(pal, self.parity)
        return col[None, :] * (bars * self.amp * (0.5 + 0.5 * f.volume))[:, None]



# --------------------------------------------------------------------------- concert rig
WARM_WHITE = np.array([1.0, 0.86, 0.66], np.float32)


class MovingHeads(Effect):
    name = "Moving Heads"
    energy = 0.65
    description = "Four moving heads in sync: unison sweeps, fans and crossings that change every 4 bars"

    def setup(self):
        self.flash = 0.0
        self.positions = [(i + 0.5) / 4 for i in range(4)]

    def draw(self, f, dt, pal, ctx):
        if f.pulse:
            self.flash = 1.0
        self.flash *= self.fall(dt, 0.12)
        bar = self.bar_position(f, ctx)
        pattern = (int(bar // 4) + self.seed) % 3
        ph = math.pi * bar * ctx["speed"]
        # Return through the home positions at phrase boundaries. All three
        # figures meet there, so no head teleports when the figure changes.
        height = min(1.0, min(bar % 4, 4 - bar % 4) * 4)
        motion = math.sin(ph) * ease_out(height)
        follow = 1 - math.exp(-dt / (0.055 * self.ts))
        out = pal(self.u * 0.1 + ctx["shift"]) * 0.02
        width = max(self.px, 0.034 + 0.02 * (1 - f.intensity))
        for i in range(4):
            home = (i + 0.5) / 4
            if pattern == 0:
                target = home + 0.12 * motion
            elif pattern == 1:
                target = home + (0.5 - home) * 0.86 * abs(motion)
            else:
                target = home + (1 if i % 2 else -1) * 0.20 * motion
            self.positions[i] += (target - self.positions[i]) * follow
            beam = gauss(self.u, self.positions[i], width)
            outer = i in (0, 3)
            col = self.role(pal, 0 if outer else 1)
            amp = 0.50 + 0.25 * f.volume + (0.25 * self.flash if outer else 0.25 * f.mid)
            out += (1 - out) * col * (beam * amp)[:, None]
        return out


class Blinders(Effect):
    name = "Blinders"
    energy = 0.9
    description = "Audience blinders: warm white hits on the big accents, fading slowly like hot lamps"

    def setup(self):
        self.hit = 0.0
        self.last = -10.0
        self.kick = 0.0

    def draw(self, f, dt, pal, ctx):
        # full blast on the big moments (drops, a loud 4-bar phrase start, learned accents),
        # a smaller hit on a loud "1"; in between the coloured lamp banks pump with the kick
        big = f.drop or (f.beat_locked and f.downbeat and self._pattern_bar % 4 == 0 and f.intensity > 0.62) or \
            (getattr(f, "accent", False) and f.intensity > 0.6)
        if big and self.t - self.last > 1.5:
            self.hit, self.last = 1.0, self.t
        elif f.beat_locked and f.downbeat and f.intensity > 0.62:
            self.hit = max(self.hit, 0.5)
        self.hit *= math.exp(-dt / 0.55)                # lamps cool down slowly
        if f.kick:
            self.kick = 1.0
        self.kick *= self.fall(dt, 0.14)
        bank = ((self.x.astype(int) // max(2, self.n // 8)) % 2 == 0).astype(np.float32)   # lamp banks
        pump = (0.03 + 0.4 * self.kick * (0.4 + 0.6 * f.volume)) * (0.35 + 0.65 * bank)
        base = pal(self.u * 0.3 + ctx["shift"]) * pump[:, None]
        lamp = WARM_WHITE[None, :] * (self.hit ** 1.3 * (0.75 + 0.25 * bank))[:, None]
        return np.clip(base + lamp, 0, 1)


class FollowSpot(Effect):
    name = "Follow Spot"
    energy = 0.25
    description = "A warm follow spot that tracks the lead, over a soft coloured backwash"

    def setup(self):
        self.pos = 0.5
        self.lvl = 0.4

    def draw(self, f, dt, pal, ctx):
        target = 0.2 + 0.6 * f.centroid if f.chroma.max() == 0 else \
            0.15 + 0.7 * (((int(np.argmax(f.chroma)) * 7) % 12) / 11.0)
        self.pos += (target - self.pos) * min(1, dt * 0.8)          # operators move smoothly
        self.lvl += ((0.45 + 0.55 * f.volume) - self.lvl) * min(1, dt * 3)
        spot = np.exp(-0.5 * ((self.u - self.pos) / 0.07) ** 2) * (0.9 + 0.1 * self.swell)
        wash = pal(self.u * 0.4 + ctx["shift"]) * (0.07 + 0.08 * f.mid + 0.05 * self.swell)
        return np.clip(wash + WARM_WHITE[None, :] * (spot * self.lvl)[:, None], 0, 1)


class HazeBeams(Effect):
    name = "Haze Beams"
    energy = 0.3
    description = "Soft wide beams through haze, slowly drifting and shimmering"

    def setup(self):
        self.p = RNG.random(3) * 10
        self.noise = np.zeros(self.n, np.float32)

    def draw(self, f, dt, pal, ctx):
        self.p += dt * np.array([0.11, -0.07, 0.05]) * (0.6 + f.intensity) * ctx["speed"]
        self.noise += (RNG.random(self.n).astype(np.float32) - self.noise) * min(1, dt * 2)
        out = np.zeros((self.n, 3), np.float32)
        for i in range(3):
            pos = 0.08 + 0.84 * float(fbm(abs(self.p[i]) * 1.6 + 23.0 * i, 3.1 * i))   # wandering, never looping
            beam = np.exp(-0.5 * ((self.u - pos) / 0.12) ** 2) * (0.75 + 0.25 * self.noise)
            out = out + self.role(pal, i)[None, :] * (beam * (0.22 + 0.55 * f.volume + 0.12 * self.swell))[:, None]
        return np.clip(out, 0, 1)


class MirrorBall(Effect):
    name = "Mirror Ball"
    energy = 0.5
    description = "Mirror-ball reflections sliding around the room, sparkling on the hi-hats"

    def setup(self):
        k = max(6, self.n // 5)
        self.pos = RNG.random(k)
        self.col = RNG.random(k)
        self.tw = np.zeros(k)

    def draw(self, f, dt, pal, ctx):
        self.pos = (self.pos + dt * 0.04 * (f.bpm / 120) * (0.7 + 0.6 * f.intensity) * ctx["speed"]) % 1.0
        if f.hihat or f.onset:
            self.tw[RNG.integers(0, len(self.tw), 2)] = 1.0
        self.tw *= self.fall(dt, 0.25)
        out = pal(self.u * 0.2 + ctx["shift"]) * 0.03
        for p, c, tw in zip(self.pos, self.col, self.tw):
            dot = self.dot(p, 0.9)
            col = 0.55 * WARM_WHITE + 0.45 * pal.swatch(c + ctx["shift"])
            out = np.maximum(out, col[None, :] * (dot * (0.45 + 0.35 * f.volume + 0.5 * tw))[:, None])
        return np.clip(out, 0, 1)


class Sunrise(Effect):
    name = "Sunrise"
    energy = 0.2
    description = "Intros and swells: warm light rises from the centre and grows with the music"

    def setup(self):
        self.lvl = 0.0

    def draw(self, f, dt, pal, ctx):
        grow = min(1.0, 0.25 + f.section_age / 16.0) if f.section != "quiet" else 0.2
        if f.section == "build":
            grow = 0.24 + 0.76 * build_progress(f)
        elif f.learned and f.role == "intro" and f.part_len > 0:
            grow = min(1.0, 0.24 + 0.76 * f.section_age / f.part_len)
        self.lvl += ((0.15 + 0.85 * f.volume) * grow - self.lvl) * min(1, dt * 1.5)
        reach = 0.2 + 0.8 * self.lvl
        shape = np.clip(1 - self.d / max(0.05, reach), 0, 1) ** 1.2
        col = pal(0.05 + 0.5 * self.d + ctx["shift"]) * 0.6 + WARM_WHITE * 0.4 * (1 - self.d)[:, None]
        return np.clip(col * (shape * (0.2 + 0.8 * self.lvl))[:, None], 0, 1)


class BeamFan(Effect):
    name = "Beam Fan"
    energy = 0.75
    description = "Beams fan open from the centre as the energy builds, snapping in on the beat"

    def setup(self):
        self.open = 0.3
        self.snap = 0.0

    def draw(self, f, dt, pal, ctx):
        target = 0.2 + 0.8 * f.intensity
        if f.section == "build":
            target = 0.18 + 0.82 * (ctx["build"] if "build" in ctx else build_progress(f))
        self.open += (target - self.open) * min(1, dt * 2)
        if f.pulse:
            self.snap = 1.0
        self.snap *= self.fall(dt, 0.15)
        spread = self.open * (1 - 0.25 * self.snap)
        out = np.zeros((self.n, 3), np.float32)
        k = 6
        for i in range(k):
            off = (i + 0.5) / k * spread * 0.5
            for pos in (0.5 - off, 0.5 + off):
                beam = self.dot(pos, 0.9)
                out = np.maximum(out, pal(i / k + ctx["shift"])[None, :] * (beam * (0.5 + 0.5 * f.volume))[:, None])
        return out


class CO2Jets(Effect):
    name = "CO2 Jets"
    energy = 0.95
    description = "CO2 cannons: white plumes blast up from the nozzles on drops and big hits"

    def setup(self):
        self.nozzles = np.array([0.12, 0.37, 0.63, 0.88])
        self.plume = np.zeros(len(self.nozzles))

    def draw(self, f, dt, pal, ctx):
        if f.drop:
            self.plume[:] = 1.0
        elif f.kick and f.kick_strength > 0.8 and f.intensity > 0.6:
            self.plume[self.pattern().integers(0, len(self.plume))] = 0.8
        self.plume *= math.exp(-dt / 0.35)
        out = pal(self.u * 0.2 + ctx["shift"]) * (0.02 + 0.12 * f.bass ** 2)
        for nz, a in zip(self.nozzles, self.plume):
            if a > 0.02:
                w = 0.03 + 0.07 * (1 - a)                    # the plume widens as it fades
                jet = np.exp(-0.5 * ((self.u - nz) / w) ** 2) * a
                out = np.maximum(out, np.array([0.95, 0.97, 1.0], np.float32)[None, :] * jet[:, None])
        return np.clip(out, 0, 1)


class TrussChase(Effect):
    name = "Truss Chase"
    energy = 0.6
    description = "Lamps on the truss chase in groups on eighth notes, turning around every bar"

    def draw(self, f, dt, pal, ctx):
        groups = 2 * ctx.get("meter", 4)
        step = int((f.bar_beat + f.beat_phase) * 2) % groups
        direction = 1 if self._pattern_bar % 2 == 0 else -1
        g = (self.x * groups / self.n).astype(int)
        head = step if direction > 0 else groups - step - 1
        lit = (g == head).astype(np.float32)
        trail = (g == head - direction).astype(np.float32) * 0.3
        col = pal((self._pattern_bar % 8) * 0.13 + g / groups * 0.2 + ctx["shift"])
        return col * ((lit + trail) * (0.4 + 0.6 * f.volume) + 0.03)[:, None]


class Silhouette(Effect):
    name = "Silhouette"
    energy = 0.55
    description = "Strong coloured backlight from the sides, the middle dark like a band in silhouette"

    def setup(self):
        self.k = 0.0

    def draw(self, f, dt, pal, ctx):
        if f.kick:
            self.k = 1.0
        self.k *= self.fall(dt, 0.2)
        edge = np.clip((self.d - 0.35) / 0.65, 0, 1) ** 1.5
        col = pal(0.15 + self.d * 0.3 + ctx["shift"])
        return col * (edge * (0.45 + 0.35 * f.volume + 0.3 * self.k))[:, None]


EFFECTS: dict[str, type[Effect]] = {cls.name: cls for cls in [
    Spectrum, SpectrumBars, Waterfall, VUCenter, BeatPulse, Ripples, Fire, Sparkle, Comets,
    Strobe, Aurora, Waves, Bounce, Notes, Harmony, Lightning, Scanner, Blocks, BassBloom,
    Rain, Plasma, Riser, TheaterChase, IdleGlow,
    Spotlights, Lasers, Pyro, Fireworks, Confetti, Lighters, Heartbeat, CodeRain, Glitch, Meteors,
    Kaleidoscope, StageWash, Duo, Converge, Tunnel, Twinkle, Candlelight, LEDBars, StrobeBars,
    MovingHeads, Blinders, FollowSpot, HazeBeams, MirrorBall, Sunrise, BeamFan, CO2Jets, TrussChase, Silhouette,
]}

# what a look is made of: the director adds what a cue lacks (a wash under beams and hits,
# hi-hat and snare accents over washes and beams)
for _n in ("Ripples", "Comets", "Bounce", "Scanner", "Chase", "Spotlights", "Converge", "Moving Heads",
           "Follow Spot", "Haze Beams", "Mirror Ball", "Beam Fan", "Truss Chase", "Meteor Shower", "Code Rain",
           "Rain", "Lighters", "Tunnel"):
    EFFECTS[_n].kind = "motion"
for _n in ("Sparkle", "Strobe", "Notes", "Lightning", "Blocks", "Lasers", "Pyro", "Fireworks", "Confetti",
           "Twinkle", "Strobe Bars", "CO2 Jets", "Glitch"):
    EFFECTS[_n].kind = "accent"
