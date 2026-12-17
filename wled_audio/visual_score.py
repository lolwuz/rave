"""Musical phrasing shared by the abstract visualizers.

Work in audio time. A note keeps its own trajectory through scene changes,
and two displays can sample the same phrase without advancing it twice.
"""
import math
from collections import deque

import numpy as np


def _ease(value):
    x = min(1., max(0., value))
    return x * x * (3. - 2. * x)


def _follow(current, target, dt, seconds):
    return current + (target - current) * (1. - math.exp(-dt / seconds))


class _PhraseMemory:
    """Recall short melodic figures without needing a beat grid or song map."""

    def __init__(self):
        self.time = self.hold = self.recall = self.shape = 0.
        self._notes = deque(maxlen=5)
        self._figures = {}

    def step(self, dt):
        self.time += dt
        self.hold -= dt
        if self.hold < 0.:
            self.recall *= math.exp(-dt / .48)

    def play(self, note, shape, period):
        # Match intervals and relative durations, so a change of key or
        # tempo can still bring the same figure back into the picture.
        if self._notes:
            gap = self.time - self._notes[-1][0]
            if gap > 1.7 * period:
                self._notes.clear()
            elif gap < .075:
                return
        self._notes.append((self.time, round(note)))
        if len(self._notes) < 5:
            return
        times, pitches = zip(*self._notes)
        if len(set(pitches)) < 3 or times[-1] - times[0] < .51:
            return
        key = tuple(b - a for a, b in zip(pitches, pitches[1:]))
        lengths = tuple((b - a) / (times[-1] - times[0]) for a, b in zip(times, times[1:]))
        prev = self._figures.get(key)
        if prev is None:
            if len(self._figures) >= 128:
                del self._figures[next(iter(self._figures))]
            self._figures[key] = lengths, self.time, shape
            return
        original, end, first_shape = prev
        if times[0] < end or self.hold > 0. or sum(abs(a - b) for a, b in zip(lengths, original)) > .32:
            return
        self.shape = first_shape
        self.recall = 1.
        self.hold = min(1.7, 2. * period)


class VisualScore:
    def __init__(self):
        self.pitch = self.confidence = self.interval = self.attack = 0.
        self._note = self._lost = self._sample_age = 0.
        self._trace = np.zeros(16, np.float32)
        self._chord = np.zeros(12, np.float32)
        self._chord_hold = self.change = 0.
        self.bass = self.mid = self.high = self.impact = 0.
        self._bass_ref = self._high_ref = self._absence = self._return_level = 0.
        self.fullness = self.backing = 1.
        self._level_ref = None
        self._rest_age = self.rest = 0.
        self._volume_ref = self._dip_age = 0.
        self.returning = self.anticipation = 0.
        self._part = None
        self._visits = {}
        self._shape = self._reprise = 0.
        self.shape = self.reprise = self.bank = self.opening = 0.
        self._running = False
        self.phrase = _PhraseMemory()

    def _lead(self, f, dt):
        note, confidence = f.lead_note, f.lead_conf
        self.phrase.step(dt)
        self.attack *= math.exp(-dt / .15)
        self.interval *= math.exp(-dt / .34)
        if note > 0. and confidence >= .18:
            diff = note - self._note if self._note else 0.
            if not self._note or abs(diff) >= .9:
                self.interval = math.tanh(diff / 6.)
                self.attack = max(self.attack, confidence)
                self._note = note
                self.phrase.play(note, self._shape, f.beat_period)
            elif f.onset:
                self.attack = max(self.attack, confidence * f.onset_strength)
            self._lost = 0.
            target = math.tanh((note - 68.) / 13.)
            self.pitch = _follow(self.pitch, target, dt, .105 - .046 * confidence)
        else:
            confidence = 0.
            self._lost += dt
            if self._lost > .18:
                self._note = 0.
                self.pitch = _follow(self.pitch, 0., dt, .55)
        self.confidence = _follow(self.confidence, confidence, dt, .055 if confidence else .23)

        # Sample at 10 Hz. Interpolate the spacing between successive
        # samples in write() so the tail glides between audio ticks.
        self._sample_age += dt
        if self._sample_age >= .1 - 1e-8:
            self._sample_age = max(0., self._sample_age - .1)
            self._trace[1:] = self._trace[:-1]
            self._trace[0] = self.pitch * self.confidence

        # Cosine distance ignores a change of volume on the same chord.
        # Re-arm only after the new chord has had a chance to settle.
        self.change *= math.exp(-dt / .42)
        self._chord_hold -= dt
        c = f.chroma
        power = float(c @ c)
        if power > .035:
            norm = math.sqrt(float(self._chord @ self._chord) * power)
            distance = 1. - float(c @ self._chord) / norm if norm > .001 else 0.
            if distance > .20 and self._chord_hold <= 0.:
                self.change = _ease((distance - .14) / .38)
                self._chord_hold = .32
            self._chord += (c - self._chord) * (1. - math.exp(-dt / .26) if norm > .001 else 1.)

    def _orchestration(self, f, dt):
        # Detect a missing register relative to *this performance*. A
        # naturally bass-light recording need not stay in a breakdown.
        self.bass = _follow(self.bass, f.bass, dt, .065 if f.bass > self.bass else .15)
        self.mid = _follow(self.mid, f.mid, dt, .085)
        self.high = _follow(self.high, f.treble, dt, .045 if f.treble > self.high else .13)
        self.impact *= math.exp(-dt / .17)
        if f.kick:
            self.impact = max(self.impact, .43 + .57 * f.kick_strength)
        self.impact = max(self.impact, _ease((f.bass - self.bass - .06) / .35))
        self._bass_ref = _follow(self._bass_ref, self.bass, dt, 3.8)
        self._high_ref = _follow(self._high_ref, self.high, dt, 3.8)
        low = _ease((self.bass / max(.12, self._bass_ref) - .32) / .56)
        air = _ease((self.high / max(.12, self._high_ref) - .31) / .60)
        support = .56 * low + .44 * air
        known = _ease((max(self._bass_ref, self._high_ref) - .075) / .14)
        sparse = known * (1. - support)
        target = 1. - sparse
        self.fullness = _follow(self.fullness, target, dt, .12 if target > self.fullness else .21)

        # A sustained hole arms one return. A normal gap between two
        # kicks, an initial note or a seek into a chorus cannot fire it.
        self.returning *= math.exp(-dt / .58)
        if self._absence >= .32:
            # Freeze the threshold while armed. During a long acoustic
            # break the rolling reference can fall to the level of a
            # sustained hum, which must not count as a new bass entrance.
            if self.bass >= self._return_level:
                self.returning = min(1., .48 + self._absence)
                self._absence = 0.
            elif low < .22 and air < .58:
                self._absence = min(2., self._absence + dt)
        elif self._bass_ref > .14 and low < .22 and air < .58:
            if not self._absence:
                self._return_level = .67 * self._bass_ref
            self._absence = min(2., self._absence + dt)
        elif low > .65:
            self._absence = 0.
        else:
            self._absence = max(0., self._absence - dt)
        if f.drop:
            self.returning = 1.
            self._absence = 0.

        # A vocal or a cymbal can keep the level high through a bass
        # rest. Settle the backing independently of the soloist. Use a
        # lower threshold on songs that have little bass to begin with.
        floor = min(.36, max(.14, 1.15 * self._bass_ref))
        weight = _ease((self.bass / floor - .30) / .70)
        bed = _ease((self.fullness - .46) / .46) * (.19 + .81 * weight)
        target = max(self.returning, bed)
        self.backing = _follow(self.backing, target, dt, .060 if target > self.backing else .14)
        self._short_break(f, dt)

    def _short_break(self, f, dt):
        # A short band stop can end before the slower fullness and backing
        # envelopes settle. Check the live low end against this song and
        # require a loss of level or treble too. A vocal can keep playing.
        db = f.level_db
        if self._level_ref is None:
            self._level_ref = db
        self._level_ref = _follow(self._level_ref, db, dt, 1.2)
        low = f.bass / max(.16, self._bass_ref)
        loss = self._level_ref - db
        thin = (low < .67 and loss > 4.) or (low < .26 and f.treble < .24)
        # A kick can arrive just before the bass meter rises. Cancel
        # a pending stop then. During a settled solo, wait for the band
        # itself so a vocal transient cannot restart the whole scene.
        if f.drop or (f.kick and self._rest_age < .19):
            self._rest_age = 0.
        elif self._bass_ref > .16 and (thin or (self._rest_age > .07 and low < .53)):
            self._rest_age = min(.19, self._rest_age + dt)
        else:
            self._rest_age = max(0., self._rest_age - 2. * dt)

        # A quick cut across the whole mix can be over before the bass
        # meter has fallen. Use the level drop and all three registers,
        # but only after a sustained loud passage. Let the next pickup
        # through without arming a full break or a bass return.
        self._volume_ref = _follow(self._volume_ref, f.volume, dt, 1.2)
        if f.kick or f.drop:
            self._dip_age = 0.
        elif self._bass_ref > .16 and loss > 5.5 and f.mid < .5 and max(f.bass, f.treble) < .6:
            self._dip_age = min(.10, self._dip_age + dt)
        else:
            self._dip_age = max(0., self._dip_age - 2. * dt)
        dip = _ease((self._dip_age - .05) / .05) * _ease((loss - 6.) / 4.)
        dip *= _ease((self._volume_ref - .70) / .07)
        self.rest = max(dip, _ease((self._rest_age - .08) / .11))

    @property
    def backing_rate(self):
        # Leave a slow current under isolated notes. Start to accelerate
        # on the very first frame of a bass return.
        return .075 + .925 * max(self.backing * self.backing, self.returning)

    def _direction(self, f, dt, seed, role, calm, build):
        # A learned group may span several section labels. Its shape
        # comes back even in a manually pinned look. With live input,
        # remember each role instead. No dependence on Python hash seeds.
        mapped = f.learned and f.movement >= 0
        if mapped:
            group = f.movement
        else:
            group = {"intro": -2, "verse": -3, "build": -4, "chorus": -5,
                     "drop": -6, "breakdown": -7}.get(role, -1)
        if group != self._part or (mapped and f.movement_visit and
                                   self._visits.get(group) != f.movement_visit):
            first = self._part is None
            self._part = group
            visits = self._visits.get(group, 0) + 1
            if mapped and f.movement_visit:
                visits = f.movement_visit
            self._visits[group] = visits
            self._shape = (seed % 4093 / 4093. + .61803399 * group) % 1.
            self._reprise = min(1., .5 * (visits - 1))
            if first:
                self.shape, self.reprise = self._shape, self._reprise
        # Echo the arrangement where this figure first appeared. Keep
        # mapped scene identities stable even across a key change.
        echo = self.phrase.recall
        shape = self._shape if mapped else self._shape + .72 * echo * (self.phrase.shape - self._shape)
        self.shape = _follow(self.shape, shape, dt, .33)
        self.reprise = _follow(self.reprise, max(self._reprise, .79 * echo), dt, .32)

        peak = role in ("chorus", "drop")
        wait = 0.
        if f.learned and f.mapped_grid and not peak:
            left = f.drop_in
            if f.next_role in ("chorus", "drop") and f.part_left > 0.:
                left = f.part_left if left < 0. else min(left, f.part_left)
            if left > 0.:
                wait = _ease(1. - left / min(1.4, max(.3, 2. * f.beat_period)))
        self.anticipation = _follow(self.anticipation, max(wait, build), dt, .065)
        # Bank towards the leading voice. The low-pass keeps snare
        # transients from shaking the camera on a sustained note.
        bearing = .60 * self.pitch * self.confidence + .32 * f.pan
        bearing += (.25 + .22 * self.change) * math.sin(math.tau * self.shape)
        self.bank = _follow(self.bank, math.tanh(bearing) * (.44 if calm else 1.), dt, .46)
        lift = .15 + .26 * self.reprise + .29 * peak + .2 * self.bass
        lift *= self.fullness * (1. - .74 * self.anticipation)
        self.opening = _follow(self.opening, min(1., lift + .73 * self.returning), dt, .20)

    def step(self, f, dt, audible, seed, role, calm, build):
        if not audible:
            if self._running:
                # Preserve the song's cast, never stale notes or a primed
                # bass return. A new song or seek gets a fresh score.
                self._running = False
                self._trace.fill(0.)
                self.phrase = _PhraseMemory()
                self._chord.fill(0.)
                self._note = self._lost = self._sample_age = self._chord_hold = 0.
                self.pitch = self.confidence = self.interval = self.attack = self.change = 0.
                self._bass_ref = self._high_ref = self._absence = self._return_level = 0.
                self.bass = self.mid = self.high = self.impact = 0.
                self.returning = self.anticipation = self.opening = 0.
                self.fullness = 1.
                self.backing = 0.
                self._level_ref = None
                self._rest_age = self.rest = 0.
                self._volume_ref = self._dip_age = 0.
            return
        self._running = True
        self._lead(f, dt)
        self._orchestration(f, dt)
        self._direction(f, dt, seed, role, calm, build)

    def write(self, dest):
        if not self._running:
            return
        dest[:4] = self.pitch, self.confidence, self.interval, self.attack
        dest[4:8] = self.fullness, self.returning, self.change, self.anticipation
        dest[8:12] = self.shape, self.reprise, self.bank, self.opening
        dest[12:16] = self.bass, self.mid, self.high, self.impact
        dest[16] = self.pitch * self.confidence
        f = self._sample_age * 10.
        dest[17:32] = self._trace[1:] * (1. - f) + self._trace[:-1] * f
