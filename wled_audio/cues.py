"""Timing for the shared visualizer and lighting show on a learned song or preview."""
from collections import deque
import math

import numpy as np

from .analysis import HOP_RATE, TONE_LO, TONE_N, Features, tone_confidence


class SongCues:
    """Combine the current audio and one song clock, including its handoffs to live timing."""

    def __init__(self):
        self.prev_t = None
        self.last_pulse = self.last_drop = -1e9
        self.live_release = False
        self.live_grid = True
        self.beat_offset = 0
        # Times are on the *input* clock, before the lighting lead. More than
        # one snare can be in flight when the user has dialled in a long lead.
        self.due = {"kick": deque(), "snare": deque()}
        self.heard = {"kick": -1e9, "snare": -1e9}

    def _drums(self, f, now, sg, pos, t, tp):
        """Only anticipate a drum that we recently heard at its recorded place.
        Consume its echo once. Fills, hats and attack strength stay live."""
        for bit, name in ((2, "kick"), (4, "snare")):
            due = self.due[name]
            while due and due[0] < now - .075:
                due.popleft()
                self.heard[name] = -1e9  # forecast failed, listen before trying again
            live = getattr(f, name)
            if live and due and due[0] <= now + .055:
                due.popleft()
                setattr(f, name, False)
            if t is None:
                continue
            if live:
                i = round((pos - sg.pos0) * HOP_RATE)
                matches = (sg.flags[max(0, i - 6):i + 6] & bit).any()
                self.heard[name] = now if matches else -1e9
            # Only advance regular strokes on the verified beat. Swung
            # notes and fills get their timing and strength from this take.
            offbeat = min(f.beat_phase, 1 - f.beat_phase) * f.beat_period > .05
            if not f.mapped_grid or offbeat or t <= pos or now - self.heard[name] > 3.0:
                continue
            first = max(0, math.floor((tp - sg.pos0) * HOP_RATE + 1e-8) + 1)
            end = int((t - sg.pos0) * HOP_RATE + 1e-8) + 1
            hits = np.flatnonzero(sg.flags[first:end] & bit)
            if len(hits):
                hop = first + int(hits[-1])
                expected = now + sg.pos0 + hop / HOP_RATE - pos
                if expected - self.heard[name] > .065:
                    due.append(expected)
                    setattr(f, name, True)
                    if name == "kick":
                        f.kick_lead = max(0., expected - now)
                        f.kick_strength = max(f.kick_strength, float(sg.kstr[hop]) / 255.)

    def _grid(self, f, sg, t, tp, offline):
        eps = 2e-5                       # float32 beat map vs float64 section times
        bi = int(np.searchsorted(sg.beats, t + eps, side="right"))
        if not 0 < bi < len(sg.beats):
            self.live_grid = True
            return
        b0, b1 = sg.beats[bi - 1], sg.beats[bi]
        gap = float(b1 - b0)
        if not .25 <= gap <= 1.3:        # missing beats or an unmetered passage
            self.live_grid = True
            return
        phase = max(0., t - b0) / gap
        # Beat This! timestamps are quantised. Use the actual gap for phase
        # and a local eight-beat span for tempo, except at a tempo change.
        left = max(0, min(bi - 4, len(sg.beats) - 9))
        right = min(len(sg.beats) - 1, left + 8)
        period = float(sg.beats[right] - sg.beats[left]) / (right - left)
        bpm = 60.0 / (period if abs(period - gap) < gap * .12 else gap)
        if f.beat_locked:
            # Matching the recording does not guarantee its beat annotations
            # are right. Use hysteresis when the drummer and grid diverge.
            drift = abs((f.beat_phase - phase + .5) % 1 - .5) * gap
            tempo_error = abs(f.bpm / bpm - 1)
            if (tempo_error > (.06 if self.live_grid else .10)
                    or drift > (.065 if self.live_grid else .10)):
                self.live_grid = True
                return
        if self.live_grid and not offline and b0 <= tp + eps and phase < .20:
            return  # the grid already passed this beat, let the live pulse finish
        if self.live_grid:
            # Joining a map mid-song shouldn't reset the camera or its trails.
            self.beat_offset = 0 if offline else round(f.beat_count + f.beat_phase - bi - phase)
        self.live_grid = False
        f.mapped_grid = True
        f.beat = bool(b0 > tp + eps)
        f.beat_phase, f.bpm, f.beat_conf, f.beat_lock = float(phase), bpm, 1.0, True
        f.beat_count = bi + self.beat_offset
        dbs = sg.downbeats
        di = int(np.searchsorted(dbs, t + eps, side="right")) - 1
        f.downbeat = di >= 0 and bool(dbs[di] > tp + eps)
        f.bar_beat = f.phrase_bar = 0
        if di >= 0:
            first = int(np.searchsorted(sg.beats, dbs[di] - eps))
            f.bar_beat = min(3, max(0, bi - first - 1))
            f.phrase_bar = max(0, di - int(np.searchsorted(dbs, t - f.section_age - eps))) % 8

    @staticmethod
    def _has_attack(sg, at):
        # A bar boundary is only a prediction. Check the nearby recording
        # before dimming a live build or firing its release ahead of time.
        hop = round((at - sg.pos0) * HOP_RATE)
        start = max(0, hop - 3)
        if (sg.flags[start:hop + 6] & 2).any():
            return True
        # A kick can begin before the impact that puts the snare on the
        # beat. Only accept that early kick with both a sharp onset and
        # a snare in the same recorded hop, right on a mapped beat.
        if not (sg.flags[max(0, hop - 8):start] & 2).any():
            return False
        impact = sg.flags[max(0, hop - 2):hop + 3]
        if not ((impact & 5) == 5).any():
            return False
        beat = int(np.searchsorted(sg.beats, at - .025))
        return beat < len(sg.beats) and bool(sg.beats[beat] <= at + .025)

    def _section(self, f, now, sg, t, tp):
        role, age = sg.role_at(t)
        di = int(np.searchsorted(sg.drops, t, side="right"))
        mapped_drop = di > 0 and bool(sg.drops[di - 1] > tp)
        f.drop_in = float(sg.drops[di] - t) if di < len(sg.drops) else -1.0
        f.movement, f.movement_sharp = sg.movement_at(t)
        # Count on the map rather than from playback history so a seek into
        # the last chorus restores the right variation immediately.
        f.movement_visit = 0
        movements = getattr(sg, "movements", None)
        if f.movement >= 0 and movements is not None:
            f.movement_visit = sum(1 for start, _, group, _ in movements
                                   if start <= t and group == f.movement)
        f.accent = bool(np.any((sg.accents > tp) & (sg.accents <= t)))
        f.learned = True
        # A soft intro can already fill the gain-controlled spectrum. Give
        # the picture the song's dynamics separately from the live bands.
        f.song_energy = float(sg.inten[int((t - sg.pos0) * HOP_RATE)]) / 255.
        rising = f.section in ("breakdown", "build")
        if rising:
            if 0 < f.drop_in < 1 and not self._has_attack(sg, sg.drops[di]):
                f.drop_in = -1.
            if mapped_drop and not self._has_attack(sg, sg.drops[di - 1]):
                mapped_drop = False
        # A real bass return can precede a late cue or be absent from an old
        # map. Stay in that release until the map catches up or the music
        # moves on. Don't start a second wind-up over the same arrival.
        elapsed = now - self.last_drop
        if self.live_release and role == "drop" and f.section == "drop":
            mapped_drop = False
        f.drop |= mapped_drop and elapsed > 4 * f.beat_period
        if role != "drop" and (f.drop or (self.live_release and (f.section == "drop" or elapsed < .45))):
            self.live_release = True
            if f.section != "drop":
                f.section_age = 0. if f.drop else elapsed
            f.role = f.section = "drop"
            f.drop_in = -1.0
            return
        self.live_release = False
        if not f.drop and elapsed > .45 and (
                (f.section == "build" and role != "build")
                or (f.section == "breakdown" and role in ("verse", "chorus", "drop"))):
            # A build missed by the map uses live elapsed time, not the
            # remaining length of a possibly very long verse.
            f.role = f.section
            if f.drop_in > 8 * f.beat_period:
                f.drop_in = -1.0
            return
        if role == f.section == "build":
            age = max(age, f.section_age)
        f.role = role
        f.section = role if role in ("drop", "breakdown", "build") else "normal"
        f.section_age = f.part_age = age
        f.part = "chorus" if role == "chorus" else "verse"
        f.part_left, f.part_len, f.next_role, f.next_len = sg.part_at(t)
        f.part_n, f.part_of = sg.peak_at(t)

    def follow(self, f: Features, now: float, dt: float, lead: float, sy, offline_bands=None) -> Features:
        """Advance one frame, even when the audio is waiting for sync."""
        sg, pos = sy.song, sy.time(now)
        t = pos + lead if pos is not None else None
        offline = offline_bands is not None
        if now - self.last_drop < .45:
            f.drop = False
        ready = (sy.locked and sy.playing and t is not None and sg.covers(t)
                 and (offline or (not f.silent and sy.in_sync(now))))
        if not ready:
            self.prev_t = None
            self.live_grid = True
            if f.drop:
                self.live_release = True
            self._drums(f, now, sg, pos, None, None)
        else:
            # The interval is open at the left. Never replay a hop on a
            # backwards clock correction, or catch up on every hit after a seek.
            tp = self.prev_t if self.prev_t is not None and abs(t - self.prev_t) < .25 else t - dt
            t = self.prev_t = max(t, tp)
            self._section(f, now, sg, t, tp)
            self._grid(f, sg, t, tp, offline)
            if offline:
                self._recorded_frame(f, sg, t, tp, offline_bands)
            else:
                self._drums(f, now, sg, pos, t, tp)
            hop = (t - sg.pos0) * HOP_RATE
            self._recorded_lead(f, sg, int(hop + 1e-8))
            # What comes next: effects can arrive on a hit instead of starting from it.
            first = int(hop + 1e-8) + 1
            ahead = sg.flags[first:first + 150]
            for bit, name in ((2, "kick_in"), (4, "snare_in")):
                hits = np.flatnonzero(ahead & bit)
                if len(hits):
                    setattr(f, name, (first + int(hits[0]) - hop) / HOP_RATE)
        if f.pulse:
            if f.beat_locked and now - self.last_pulse < .45 * f.beat_period:
                f.beat = f.downbeat = False
            else:
                self.last_pulse = now
        if f.drop:
            self.last_drop = now
        return f

    @staticmethod
    def _recorded_lead(f, sg, i):
        """Fill a missing or weak live estimate only inside verified playback."""
        if f.lead_conf >= .35:
            return
        tone, clarity = getattr(sg, "tone", None), getattr(sg, "tclr", None)
        if tone is None or clarity is None or not 0 <= i < min(len(tone), len(clarity)):
            return
        note = int(tone[i])
        if not TONE_LO <= note < TONE_LO + TONE_N:
            return
        # Stored pitches have already been time-aligned by the recorder.
        # Require three consecutive clear hops containing this one. Voting
        # alone would follow two pitches alternating every other frame.
        span = range(max(0, i - 2), min(i + 3, len(tone), len(clarity)))
        support = [int(clarity[j]) if tone[j] == note else 0 for j in span]
        strength = max((min(support[j:j+3]) for j in range(len(support) - 2)), default=0)
        confidence = tone_confidence(strength)
        if confidence >= .2 and confidence > f.lead_conf:
            # A brief excursion to a harmonic between two identical
            # pitches is usually an overtone taking over the old tracker.
            # Only bridge a bounded blip, never a sustained octave leap.
            left = right = i
            while left > max(0, i - 8) and tone[left - 1] == note:
                left -= 1
            while right + 1 < min(len(tone), len(clarity), left + 9) and tone[right + 1] == note:
                right += 1
            if left and right - left < 8 and right + 1 < min(len(tone), len(clarity)):
                prev = int(tone[left - 1])
                if (TONE_LO <= prev < TONE_LO + TONE_N and abs(prev - note) == 12 and tone[right + 1] == prev
                        and min(clarity[left - 1], clarity[right + 1]) >= 84):
                    note = prev
            f.lead_note, f.lead_conf = float(note), confidence

    @staticmethod
    def _recorded_frame(f, sg, t, tp, idx):
        """A standalone map sampler has no analyzer to supply live events."""
        i0 = max(0, math.floor((tp - sg.pos0) * HOP_RATE + 1e-8) + 1)
        i1 = int((t - sg.pos0) * HOP_RATE + 1e-8) + 1
        flags = int(np.bitwise_or.reduce(sg.flags[i0:i1]))
        f.onset, f.kick, f.snare, f.hihat = (bool(flags & bit) for bit in (1, 2, 4, 8))
        f.kick_strength = float(sg.kstr[i0:i1].max(initial=0)) / 255.
        f.onset_strength = max(.6, f.kick_strength) if f.onset else 0.
        f.bands_fast = sg.bands[i1 - 1].astype(np.float32) / 255.
        f.bands = sg.bands[min(i0, i1 - 1):i1].max(axis=0).astype(np.float32) / 255.
        f.bass, f.mid, f.treble = (float(f.bands[band].mean()) for band in idx)
        f.volume = float(sg.vol[i1 - 1]) / 255.
        f.intensity = .3 + .7 * float(sg.inten[i1 - 1]) / 255.
        f.silent = False
