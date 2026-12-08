"""Effects made to be played by hand (the pads of a MIDI controller).

Unlike the show's effects they don't listen to the music: a hit starts the moment the pad
goes down, how hard it was struck sets how big it is, holding the pad keeps it going and
letting go lets it die away. Each draws only its own light on black; the controller lays
that over whatever is showing.

    hit = HIT_FX["jets"](n)
    hit.press(velocity)            # 0..1
    frame = hit.render(dt, pal)    # (n, 3) in 0..1, or None when it has died away
    hit.release()
"""
from __future__ import annotations

import math

import numpy as np

from .effects import WARM_WHITE, gauss, noise

RNG = np.random.default_rng()
WHITE = np.ones(3, np.float32)
COLD = np.array([0.86, 0.94, 1.0], np.float32)


class Hit:
    def __init__(self, n: int):
        self.n = n
        self.u = (np.arange(n, dtype=np.float32) + 0.5) / n
        self.px = 1.0 / n
        self.held = False
        self.vel = 1.0
        self.age = 0.0          # seconds since the pad went down
        self.off = 0.0          # seconds since it came up
        self.t = 0.0
        self.setup()

    def setup(self):
        pass

    def press(self, vel: float):
        self.held, self.vel, self.age, self.off = True, float(min(1.0, max(0.15, vel))), 0.0, 0.0
        self.on_press()

    def release(self):
        self.held = False
        self.on_release()

    def on_press(self):
        pass

    def on_release(self):
        pass

    def render(self, dt: float, pal):
        self.t += dt
        self.age += dt
        if not self.held:
            self.off += dt
        return self.draw(dt, pal)

    def splat(self, out: np.ndarray, pos: np.ndarray, cols: np.ndarray):
        """Points shared between their two nearest LEDs, so moving sparks glide."""
        x = np.asarray(pos) * self.n - 0.5
        i0 = np.floor(x).astype(int)
        w1 = (x - i0)[:, None]
        for i, w in ((i0, 1.0 - w1), (i0 + 1, w1)):
            ok = (i >= 0) & (i < self.n)
            if ok.any():
                np.maximum.at(out, i[ok], (cols * w)[ok])
        return out

    def draw(self, dt, pal):  # pragma: no cover
        raise NotImplementedError


class Jets(Hit):
    """CO2 cannons: four plumes punch up hard and cold, roar while the pad is held and
    drift apart into mist when it is let go."""
    NOZZLES = (0.12, 0.37, 0.63, 0.88)

    def setup(self):
        self.power = 0.0

    def on_press(self):
        self.power = 1.0

    def draw(self, dt, pal):
        if not self.held:
            self.power *= math.exp(-dt / 0.38)
            if self.power < 0.015:
                return None
        punch = math.exp(-self.age / 0.07)                                  # the first blast is the hardest
        width = 0.012 + 0.026 * (1 - math.exp(-self.age / 0.12)) + 0.11 * (1 - self.power)
        out = np.zeros(self.n, np.float32)
        for k, nz in enumerate(self.NOZZLES):
            roar = 0.8 + 0.2 * noise(self.u * 55 + k * 9.1, self.t * 16)     # turbulence in the plume
            out = np.maximum(out, gauss(self.u, nz, width) * roar)
        amp = self.power * (0.55 + 0.45 * self.vel) * (0.8 + 0.2 * punch)
        col = COLD * (1 - 0.5 * punch) + WHITE * 0.5 * punch
        return np.clip(out * amp, 0, 1)[:, None] * col[None, :]


class Fireworks(Hit):
    """A shell bursts the moment the pad is hit: a white-hot core, then sparks in the song's
    colours that fly out, slow down and twinkle away. Held: a finale, burst after burst."""

    def setup(self):
        self.s = np.zeros((0, 5), np.float32)        # pos, speed, life, whole life, colour
        self.cores: list = []                        # [pos, age]
        self.next = 0.0

    def _burst(self):
        k = int(12 + 22 * self.vel)
        at = float(RNG.uniform(0.14, 0.86))
        life = RNG.uniform(0.7, 1.5, k) * (0.7 + 0.5 * self.vel)
        sp = np.stack([np.full(k, at), RNG.normal(0, 0.42, k) * (0.6 + 0.6 * self.vel), life, life,
                       np.full(k, RNG.random()) + RNG.normal(0, 0.05, k)], 1).astype(np.float32)
        self.s = np.vstack([self.s, sp])[-260:]
        self.cores.append([at, 0.0])

    def on_press(self):
        self._burst()
        self.next = 0.3

    def draw(self, dt, pal):
        if self.held:
            self.next -= dt
            if self.next <= 0:
                self._burst()
                self.next = float(RNG.uniform(0.18, 0.34))
        out = np.zeros((self.n, 3), np.float32)
        for c in self.cores:
            c[1] += dt
            out = np.maximum(out, (gauss(self.u, c[0], 0.012 + 0.25 * c[1]) * math.exp(-c[1] / 0.07))[:, None]
                             * WHITE[None, :])
        self.cores = [c for c in self.cores if c[1] < 0.4]
        s = self.s
        if len(s):
            s[:, 0] += s[:, 1] * dt
            s[:, 1] *= math.exp(-dt / 0.32)
            s[:, 2] -= dt
            s = self.s = s[(s[:, 2] > 0) & (s[:, 0] > -0.03) & (s[:, 0] < 1.03)]
        if len(s):
            young = (s[:, 2] / s[:, 3])[:, None]
            heat = young ** 4                                               # white-hot, then colour
            twinkle = np.where(young < 0.45, RNG.uniform(0.35, 1.0, (len(s), 1)), 1.0)
            cols = (pal.swatch(s[:, 4]) * (1 - heat) + heat) * (young ** 0.6) * twinkle
            self.splat(out, s[:, 0], cols.astype(np.float32))
        elif not self.held and not self.cores:
            return None
        return out


class MirrorBall(Hit):
    """A mirror ball catches the light: dots of warm white and colour drift across the whole
    strip and glint. Hit harder for a faster ball; they fade when the pad is let go."""

    def setup(self):
        k = max(7, self.n // 5)
        self.pos = RNG.random(k)
        self.col = RNG.random(k)
        self.ph = RNG.random(k) * 6.28
        self.size = RNG.uniform(0.7, 1.3, k)
        self.env = 0.0

    def draw(self, dt, pal):
        self.env += ((1.0 if self.held else 0.0) - self.env) * min(1.0, dt / (0.08 if self.held else 0.5))
        if self.env < 0.01 and not self.held:
            return None
        self.pos = (self.pos + dt * 0.07 * (0.5 + 1.2 * self.vel)) % 1.0
        out = np.zeros((self.n, 3), np.float32)
        for p, c, ph, sz in zip(self.pos, self.col, self.ph, self.size):
            glint = 0.45 + 0.55 * max(0.0, math.sin(self.t * 5.0 + ph)) ** 6      # a facet turns into the light
            col = 0.55 * WARM_WHITE + 0.45 * pal.swatch(c)
            out = np.maximum(out, col[None, :] * (gauss(self.u, p, sz * 0.9 * self.px + 0.004) * glint)[:, None])
        return out * (self.env * (0.6 + 0.4 * self.vel))


class Shockwave(Hit):
    """A ring of light bursts out of the middle and runs to both ends, white at its front and
    the song's colour behind. Held: wave after wave."""

    def setup(self):
        self.rings: list = []       # [radius, strength]
        self.next = 0.0

    def on_press(self):
        self.rings.append([0.0, self.vel])
        self.next = 0.26

    def draw(self, dt, pal):
        if self.held:
            self.next -= dt
            if self.next <= 0:
                self.rings.append([0.0, self.vel * 0.85])
                self.next = 0.26
        if not self.rings:
            return None
        out = np.zeros((self.n, 3), np.float32)
        d = np.abs(self.u - 0.5)
        col = pal.roles[2]
        for r in self.rings:
            r[0] += dt * (0.75 + 0.5 * r[1]) * (1.0 - 0.6 * r[0])           # fast out of the middle, slowing
            fade = (1.0 - r[0] / 0.56) ** 1.3 if r[0] < 0.56 else 0.0
            front = gauss(d, r[0], 0.018 + 0.04 * r[0])
            wake = np.where(d < r[0], np.exp(-(r[0] - d) / 0.11), 0.0) * 0.65
            amp = fade * (0.5 + 0.5 * r[1])
            out = np.maximum(out, (front[:, None] * (0.6 * WHITE + 0.4 * col)[None, :] + wake[:, None] * col[None, :])
                             * amp)
        self.rings = [r for r in self.rings if r[0] < 0.56]
        return np.clip(out, 0, 1)


class Riser(Hit):
    """Hold to wind it up: light climbs in from both ends, flickering faster and whiter the
    longer you hold (full after about two seconds). Let go and it goes off: a white flash and
    a wave out of the middle, as big as the wind-up."""

    def setup(self):
        self.lvl = 0.0
        self.bang = 0.0
        self.ph = 0.0
        self.wave = 1.0

    def on_press(self):
        self.lvl, self.bang, self.ph = 0.0, 0.0, 0.0

    def on_release(self):
        self.bang = 0.35 + 0.65 * self.lvl
        self.wave = 0.0

    def draw(self, dt, pal):
        if self.held:
            self.lvl = min(1.0, self.lvl + dt / 2.0)
            self.ph += dt * (3.0 + 15.0 * self.lvl ** 1.5)
            reach = 0.5 * self.lvl ** 0.8                                    # how far in from each end
            d = 0.5 - np.abs(self.u - 0.5)                                   # 0 at the ends .. 0.5 in the middle
            body = np.clip((reach - d) / 0.03 + 1.0, 0, 1) * (0.35 + 0.65 * np.clip(d / max(reach, 0.02), 0, 1))
            flick = 0.55 + 0.45 * (1.0 if self.ph % 1.0 < 0.5 else 0.25)
            white = self.lvl ** 2
            col = pal(0.1 + d * 0.6) * (1 - white) + white
            return col * (body * flick * (0.55 + 0.45 * self.lvl) * (0.6 + 0.4 * self.vel))[:, None]
        self.bang *= math.exp(-dt / 0.42)
        self.wave += dt * 1.1
        if self.bang < 0.012:
            return None
        d = np.abs(self.u - 0.5)
        front = gauss(d, self.wave * 0.5, 0.05) * 0.5 if self.wave < 1.2 else np.zeros(self.n, np.float32)
        lv = np.clip((self.bang ** 1.3 + front * self.bang) * (0.6 + 0.4 * self.vel), 0, 1)
        return lv[:, None] * WARM_WHITE[None, :]


class Sweep(Hit):
    """A beam races from one end of the strip to the other with a tail of light behind it;
    every hit goes the other way. Held: it keeps bouncing between the ends."""

    def setup(self):
        self.dir = -1
        self.pos = 0.0
        self.run = False
        self.trail = np.zeros((self.n, 3), np.float32)

    def on_press(self):
        self.dir = -self.dir
        self.pos = -0.03 if self.dir > 0 else 1.03
        self.run = True

    def draw(self, dt, pal):
        self.trail *= math.exp(-dt / 0.16)
        if self.run:
            step = dt * (1.5 + 1.5 * self.vel)
            for _ in range(3):                                               # no gaps in the tail at high speed
                self.pos += self.dir * step / 3
                head = gauss(self.u, self.pos, 0.014)
                col = 0.5 * WHITE + 0.5 * pal.roles[0]
                self.trail = np.maximum(self.trail, head[:, None] * col[None, :] * (0.6 + 0.4 * self.vel))
            if not -0.04 <= self.pos <= 1.04:
                if self.held:
                    self.dir = -self.dir
                else:
                    self.run = False
        elif self.trail.max() < 0.012:
            return None
        return self.trail


class Flash(Hit):
    """The whole strip flashes in the song's main colour, a coloured blinder. Held: it stays."""

    def setup(self):
        self.amp = 0.0

    def on_press(self):
        self.amp = 1.0

    def draw(self, dt, pal):
        if not self.held:
            self.amp *= math.exp(-dt / 0.32)
            if self.amp < 0.012:
                return None
        hot = math.exp(-self.age / 0.05) * 0.5
        col = pal.roles[0] * (1 - hot) + hot
        return np.tile(col[None, :] * (self.amp ** 1.3 * (0.45 + 0.55 * self.vel)), (self.n, 1)).astype(np.float32)


class Glitter(Hit):
    """White glitter over the whole strip for as long as the pad is held: harder is denser."""

    def setup(self):
        self.lv = np.zeros(self.n, np.float32)
        self.acc = 0.0

    def draw(self, dt, pal):
        self.lv *= math.exp(-dt / 0.11)
        if self.held:
            self.acc += dt * self.n * (1.5 + 7.0 * self.vel)
            k = int(self.acc)
            self.acc -= k
            if k:
                self.lv[RNG.integers(0, self.n, k)] = RNG.uniform(0.6, 1.0, k)
        elif self.lv.max() < 0.02:
            return None
        return self.lv[:, None] * WHITE[None, :]


class Lightning(Hit):
    """A bolt: a stretch of the strip flickers blue-white two or three times and is gone.
    Held: it keeps striking, somewhere else every time."""

    def setup(self):
        self.shape = np.zeros(self.n, np.float32)
        self.flick: list = []        # times (s after the strike) of the flickers still to come
        self.amp = 0.0
        self.since = 0.0
        self.next = 0.0

    def _strike(self):
        a = float(RNG.uniform(0.0, 0.6))
        b = a + float(RNG.uniform(0.3, 0.75))
        inside = np.clip((self.u - a) / 0.04, 0, 1) * np.clip((b - self.u) / 0.04, 0, 1)
        jag = 0.35 + 0.65 * noise(self.u * 30 + RNG.uniform(0, 99), RNG.uniform(0, 99))
        self.shape = (inside * jag).astype(np.float32)
        self.flick = sorted(RNG.uniform(0.04, 0.22, int(RNG.integers(1, 3))).tolist())
        self.amp, self.since = 1.0, 0.0

    def on_press(self):
        self._strike()
        self.next = float(RNG.uniform(0.3, 0.55))

    def draw(self, dt, pal):
        self.since += dt
        self.amp *= math.exp(-dt / 0.05)
        if self.flick and self.since >= self.flick[0]:
            self.flick.pop(0)
            self.amp = float(RNG.uniform(0.55, 0.95))
        if self.held:
            self.next -= dt
            if self.next <= 0:
                self._strike()
                self.next = float(RNG.uniform(0.3, 0.55))
        elif self.amp < 0.012 and not self.flick:
            return None
        return (self.shape * (self.amp * (0.5 + 0.5 * self.vel)))[:, None] * COLD[None, :]


HIT_FX: dict[str, type[Hit]] = {"jets": Jets, "fireworks": Fireworks, "mirror": MirrorBall, "shockwave": Shockwave,
                                "riser": Riser, "sweep": Sweep, "flash": Flash, "glitter": Glitter,
                                "lightning": Lightning}
