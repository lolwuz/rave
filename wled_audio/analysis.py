"""Real-time music analysis at a fixed 100 Hz hop rate.

Produces, per hop:
  * 24 log-spaced spectrum bands with automatic gain control (0..1)
  * bass / mid / treble envelopes and overall volume
  * onset events (any, kick, snare, hi-hat) from log spectral flux
  * a tempo estimate (BPM) and a phase-locked beat oscillator
  * song-relative intensity and section detection (breakdown / build / drop)
  * a 12-bin chroma vector (which notes are sounding) and spectral centroid
  * slow statistics used by the heuristic genre fallback
"""
from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass, field

import numpy as np

HOP_RATE = 100           # analysis frames per second
BAND_FALL = 0.11         # how fast a band's level falls per hop (rise: 0.7): ~85 ms. Slower than a
                         # single hop-to-hop dip in the spectrum, so drawn spectra don't shimmer
VOL_FALL = 0.09          # same for the overall volume: ~105 ms
NB = 24                  # spectrum bands
TONE_LO, TONE_N = 55, 37 # the note that leads the music: from this MIDI note (G3, 196 Hz), this many semitones up
TONE_DELAY = 6           # hops its longer window hears later than the spectrum's
F_LO, F_HI = 30.0, 16000.0


@dataclass
class Features:
    t: float = 0.0
    silent: bool = True
    volume: float = 0.0
    level_db: float = -100.0
    bands: np.ndarray = field(default_factory=lambda: np.zeros(NB, np.float32))
    bands_fast: np.ndarray = field(default_factory=lambda: np.zeros(NB, np.float32))
    bass: float = 0.0
    mid: float = 0.0
    treble: float = 0.0
    # events since the previous engine tick
    onset: bool = False
    kick: bool = False
    snare: bool = False
    hihat: bool = False
    beat: bool = False
    drop: bool = False
    kick_strength: float = 0.0
    onset_strength: float = 0.0
    # rhythm
    bpm: float = 120.0
    beat_conf: float = 0.0
    beat_lock: bool | None = None   # the tracked beat is trusted (with hysteresis); None = judge by beat_conf
    beat_phase: float = 0.0     # 0..1 within the current beat
    beat_count: int = 0
    downbeat: bool = False      # this beat is the "1" of a bar (switches happen here)
    bar_beat: int = 0
    phrase_bar: int = 0         # 0..7: bar within the current 8-bar phrase (live estimate)           # 0..3: position of the current beat in its bar
    # structure
    intensity: float = 0.5      # loudness relative to the recent song average
    section: str = "quiet"      # quiet / normal / breakdown / build / drop
    section_age: float = 0.0    # seconds since the section started
    part: str = "verse"         # verse / chorus (song-relative energy, with hysteresis)
    part_age: float = 0.0
    song_age: float = 0.0       # seconds since the song started
    role: str = ""              # learned song: exact cue for this moment (intro/verse/chorus/...)
    drop_in: float = -1.0       # learned song: seconds until the next drop (-1 = unknown)
    learned: bool = False       # these features come from the learned song map
    movement: int = -1          # learned song: colour group of the current movement
    movement_sharp: float = 0.0 # how sudden the change into this movement was (0..1)
    accent: bool = False        # learned song: a big accent lands now
    kick_in: float = -1.0       # learned song: seconds until the next kick / snare (-1 = unknown)
    snare_in: float = -1.0
    part_n: int = 0             # learned song: this is the n-th chorus / drop of the song ...
    part_of: int = 0            # ... out of this many (0 = unknown)
    part_left: float = -1.0     # learned song: seconds until this part of the song ends (-1 = unknown)
    part_len: float = -1.0      # learned song: how long this part is in all
    next_role: str = ""         # learned song: the part that comes next, and how long that one is
    next_len: float = -1.0
    pan: float = 0.0            # stereo balance of this moment: -1 left .. 1 right (0 = centre / mono)
    # tonal
    chroma: np.ndarray = field(default_factory=lambda: np.zeros(12, np.float32))
    centroid: float = 0.5       # 0 (dark) .. 1 (bright)

    @property
    def pulse(self) -> bool:
        """Best 'hit' signal: tracked beat when confident, else raw kick."""
        return self.beat if self.beat_locked else self.kick

    @property
    def beat_locked(self) -> bool:
        return self.beat_lock if self.beat_lock is not None else self.beat_conf >= 0.35

    @property
    def beat_period(self) -> float:
        return 60.0 / max(40.0, self.bpm)


def _ema_coef(tau_s: float) -> float:
    return 1.0 - math.exp(-1.0 / (HOP_RATE * tau_s))


class Analyzer:
    def __init__(self, rate: int):
        self.lead_s = 0.0          # predict beats this far ahead (latency compensation)
        self.recorder = None       # song learning recorder (learn.Recorder) or None
        self._tone = (0, 1)
        self.tone_on = False       # work out the leading note every hop (song learning asks for it)
        self.tone_log = deque(maxlen=64)   # (hop number, MIDI note, how clear 0..255) of the last hops
        self.set_rate(rate)
        self.sensitivity = 1.0

    # ---------------------------------------------------------------- setup
    def set_rate(self, rate: int):
        self.rate = rate
        self.hop = rate // HOP_RATE
        self.n_fft = int(2 ** round(math.log2(rate * 0.0427)))   # 2048 @ 48 kHz
        self.window = np.hanning(self.n_fft).astype(np.float32)
        self.frame = np.zeros(self.n_fft, np.float32)
        self.pending = np.zeros(0, np.float32)
        freqs = np.fft.rfftfreq(self.n_fft, 1.0 / rate)
        self.freqs = freqs
        binw = freqs[1]

        edges_hz = np.geomspace(F_LO, min(F_HI, rate / 2 * 0.95), NB + 1)
        edges = np.maximum(1, np.round(edges_hz / binw).astype(int))
        for i in range(1, len(edges)):
            if edges[i] <= edges[i - 1]:
                edges[i] = edges[i - 1] + 1
        self.edges = edges
        self.band_hz = np.sqrt(edges_hz[:-1] * edges_hz[1:])
        self.bass_idx = np.where(self.band_hz < 160)[0]
        self.mid_idx = np.where((self.band_hz >= 250) & (self.band_hz < 2500))[0]
        self.treble_idx = np.where(self.band_hz >= 4000)[0]
        self.kick_idx = np.where((self.band_hz >= 35) & (self.band_hz < 140))[0]
        self.snare_idx = np.where(((self.band_hz >= 180) & (self.band_hz < 450)) |
                                  ((self.band_hz >= 1800) & (self.band_hz < 5000)))[0]
        self.hat_idx = np.where(self.band_hz >= 7000)[0]

        # chroma map: fft bin -> pitch class (110 Hz .. 4 kHz)
        valid = (freqs >= 110) & (freqs <= 4000)
        self.chroma_bins = np.where(valid)[0]
        midi = 69 + 12 * np.log2(freqs[self.chroma_bins] / 440.0)
        self.chroma_pc = np.round(midi).astype(int) % 12
        self.flat_bins = np.where((freqs >= 200) & (freqs <= 8000))[0]
        # the leading note: a window four times as long tells semitones apart from 200 Hz up
        self.tone_n = self.n_fft * 4
        self.tone_frame = np.zeros(self.tone_n, np.float32)
        self.tone_window = np.hanning(self.tone_n).astype(np.float32)
        tf = np.fft.rfftfreq(self.tone_n, 1.0 / rate)
        self.tone_bins = np.where((tf >= 190) & (tf <= 4300))[0]
        self.tone_semi = np.clip(np.round(69 + 12 * np.log2(tf[self.tone_bins] / 440.0)).astype(int) - TONE_LO, 0, TONE_N + 18)
        self.reset()

    def reset(self):
        self.t = 0.0
        self.db_prev = np.full(NB, -100.0)
        self.ref = np.full(NB, -60.0)
        self.vol_ref = -40.0
        self.bands_s = np.zeros(NB, np.float32)
        self.bands_n = np.zeros(NB, np.float32)
        self.silent = True
        self.silent_count = 0
        self.loud_count = 0
        self.level_db = -100.0
        self.volume = 0.0
        # onset detection histories
        self._oh = np.zeros((4, 60), np.float32)      # last 60 fluxes: all, kick, snare, hat
        self._oh_n = 0
        self.last_onset = [-1.0, -1.0, -1.0, -1.0]
        # beat tracking
        self.oenv = np.zeros(600, np.float32)       # 6 s onset envelope
        self.raw_ring = np.full((2, 600), -100.0, np.float32)   # 6 s of raw loudness / bass dB
        self.period = 50.0                           # frames per beat (120 BPM); glides to period_t
        self.period_t = 50.0                         # the tempo estimate
        self._phase_adj = 0.0                        # phase correction still to be paid out
        self.cand = None
        self.cand_n = 0
        self.beat_conf = 0.0
        self.beat_lock = False                       # hits follow the tracked beat (else raw kicks)
        self.phase = 0.0
        self.out_phase = 0.0
        self._lp_prev = 0.0
        self.beat_count = 0
        # which beat of the bar is the "1"? evidence per beat position (decays per beat):
        self.bar_acc = np.zeros(4)      # kicks land there
        self.bar_snare = np.zeros(4)    # snares land on 2 and 4, so not the 1
        self.bar_harm = np.zeros(4)     # chords / bass notes change there
        self.bar_jump = np.zeros(4)     # song parts start there (big loudness jumps)
        self.bar_offset = 0
        self._bchroma = np.zeros(12)    # chroma summed over the current beat
        self._bchroma_n = 0
        self._prev_bchroma = None
        self._beat_hops = deque(maxlen=12)   # hop index of the recent beats
        self.phrase_start = 0           # beat_count where the current 8-bar phrase began
        self.hops = 0
        # structure
        self.e_short = self.e_long = -40.0
        self.b_short = self.b_long = -40.0
        self.intensity = 0.5
        self.section = "quiet"
        self.section_t = 0.0
        self.low_bass_t = 0.0
        self.int_hist = deque(maxlen=300)
        # verse / chorus
        self.e_mid = self.t_mid = -40.0
        self.e_song = self.t_song = None
        self.part = "verse"
        self.part_t = 0.0
        self.part_score_t = 0.0
        self.song_t0 = 0.0
        # tonal
        self.chroma = np.zeros(12, np.float32)
        self.centroid = 0.5
        # slow stats for heuristic genre
        self.stat = dict(onset_rate=0.0, bass_ratio=0.3, centroid=0.5, flatness=0.2,
                         dyn=6.0, beat_conf=0.0, bpm=120.0)
        self._onsets_1s = deque()
        self.loud_hist = deque(maxlen=1000)
        self._events = self._new_events()

    @staticmethod
    def _new_events():
        return dict(onset=False, kick=False, snare=False, hihat=False, beat=False, drop=False, downbeat=False,
                    kick_strength=0.0, onset_strength=0.0)

    # ---------------------------------------------------------------- processing
    def feed(self, samples: np.ndarray):
        """Feed new mono samples; runs as many 10 ms hops as are available."""
        if len(samples):
            self.pending = np.concatenate([self.pending, samples]) if len(self.pending) else samples
        while len(self.pending) >= self.hop:
            chunk = self.pending[: self.hop]
            self.pending = self.pending[self.hop:]
            if self.recorder is not None:
                self.recorder.push_audio(chunk, self.rate)
            fr = self.frame                      # slide the FFT window in place (np.roll copies)
            fr[:-self.hop] = fr[self.hop:]
            fr[-self.hop:] = chunk
            tone = self.tone_on or self.recorder is not None
            if tone:
                fr = self.tone_frame
                fr[:-self.hop] = fr[self.hop:]
                fr[-self.hop:] = chunk
                self._tone = self._lead_note()
            self._hop()
            if tone:
                self.tone_log.append((self.hops, *self._tone))

    def _lead_note(self) -> tuple[int, int]:
        """(MIDI note, how clear 1..255) of the note that stands out of the music right now.
        Every semitone's energy plus that of its overtones; a drum hit or noise has no clear one."""
        spec = np.fft.rfft(self.tone_frame * self.tone_window)[self.tone_bins]
        s = np.sqrt(np.bincount(self.tone_semi, weights=spec.real ** 2 + spec.imag ** 2, minlength=TONE_N + 19))
        sal = s[:TONE_N] + 0.6 * s[12:TONE_N + 12] + 0.4 * s[19:TONE_N + 19]
        tot = float(sal.sum())
        if tot < 1e-6:
            return 0, 1
        m = int(np.argmax(sal))
        return TONE_LO + m, int(min(255, max(1, float(sal[m]) / tot * 900.0)))

    def _onset_stats(self, fluxes):
        """Add this hop's fluxes (all, kick, snare, hat) to the 60-hop histories; their means
        and standard deviations in one go (the four rows of one array)."""
        oh = self._oh
        oh[:, :-1] = oh[:, 1:]
        oh[:, -1] = fluxes
        self._oh_n = min(oh.shape[1], self._oh_n + 1)
        if self._oh_n < 10:
            return None
        arr = oh[:, oh.shape[1] - self._oh_n:]
        return arr.mean(axis=1), arr.std(axis=1)

    def _onset(self, i: int, stats, value: float, k: float, min_gap: float, floor: float) -> float:
        if stats is None:
            return 0.0
        mu, sd = stats[0][i], stats[1][i]
        thr = mu + k * sd + floor
        if value > thr and self.t - self.last_onset[i] >= min_gap and not self.silent:
            self.last_onset[i] = self.t
            return float(min(1.0, (value - thr) / (sd + 1e-3) * 0.5 + 0.5))
        return 0.0

    def _hop(self):
        self.t += 1.0 / HOP_RATE
        self.hops += 1
        x = self.frame
        rms = float(np.sqrt(np.mean(x[-self.hop * 4:] ** 2)) + 1e-12)
        self.level_db = 20 * math.log10(rms)

        # silence gate with hysteresis
        if self.level_db < -62:
            self.silent_count += 1
            self.loud_count = 0
        else:
            self.loud_count += 1
            self.silent_count = 0
        if self.silent and self.loud_count > 3:
            self.silent = False
        elif not self.silent and self.silent_count > 40:
            self.silent = True

        spec = np.fft.rfft(x * self.window)
        power = (spec.real ** 2 + spec.imag ** 2) / self.n_fft
        cs = np.concatenate([[0.0], np.cumsum(power)])
        e = cs[self.edges[1:]] - cs[self.edges[:-1]]
        db = 10 * np.log10(e + 1e-10)

        # ---- automatic gain control per band
        decay = 0.035  # dB per hop -> 3.5 dB/s
        self.ref = np.where(db > self.ref, db, self.ref - decay)
        gref = self.ref.max()
        ref_eff = np.maximum(self.ref, gref - 22.0)
        rng = 30.0 / max(0.3, self.sensitivity)
        norm = np.clip((db - (ref_eff - rng)) / rng, 0.0, 1.0) ** 1.6
        if self.silent:
            norm *= 0.0
        self.bands_n = norm.astype(np.float32)
        up = norm > self.bands_s
        self.bands_s = np.where(up, self.bands_s + (norm - self.bands_s) * 0.7,
                                self.bands_s + (norm - self.bands_s) * BAND_FALL).astype(np.float32)

        total_db = 10 * math.log10(float(power.sum()) + 1e-10)
        self.vol_ref = total_db if total_db > self.vol_ref else self.vol_ref - decay
        vol = max(0.0, min(1.0, (total_db - (self.vol_ref - rng)) / rng)) ** 1.4
        if self.silent:
            vol = 0.0
        self.volume += (vol - self.volume) * (0.6 if vol > self.volume else VOL_FALL)

        # ---- onsets (log spectral flux)
        diff = np.maximum(0.0, db - self.db_prev)
        self.db_prev = db
        flux_all = float(diff.mean())
        flux_kick = float(diff[self.kick_idx].mean()) if len(self.kick_idx) else 0.0
        flux_snare = float(diff[self.snare_idx].mean()) if len(self.snare_idx) else 0.0
        flux_hat = float(diff[self.hat_idx].mean()) if len(self.hat_idx) else 0.0
        ev = self._events
        stats = self._onset_stats((flux_all, flux_kick, flux_snare, flux_hat))
        s_on = self._onset(0, stats, flux_all, 1.3, 0.09, 0.3)
        if s_on:
            ev["onset"] = True
            ev["onset_strength"] = max(ev["onset_strength"], s_on)
            self._onsets_1s.append(self.t)
        s_kick = self._onset(1, stats, flux_kick, 1.4, 0.16, 0.8)
        if s_kick:
            ev["kick"] = True
            ev["kick_strength"] = max(ev["kick_strength"], s_kick)
            k = (self.beat_count + (1 if self.out_phase > 0.5 else 0)) % 4   # nearest beat position
            self.bar_acc[k] += s_kick
        s_sn = self._onset(2, stats, flux_snare, 1.5, 0.12, 0.6)
        if s_sn:
            ev["snare"] = True
            self.bar_snare[(self.beat_count + (1 if self.out_phase > 0.5 else 0)) % 4] += s_sn
        s_hh = self._onset(3, stats, flux_hat, 1.5, 0.07, 0.6)
        if s_hh:
            ev["hihat"] = True

        # ---- beat tracking
        self.oenv[:-1] = self.oenv[1:]                  # in place: np.roll would copy every hop
        self.oenv[-1] = 0.5 * flux_all + 0.5 * flux_kick
        if self.hops % 25 == 0 and not self.silent:
            self._estimate_tempo()
        # the clock glides to the estimate: tempo over ~0.2 s, and a phase correction is paid
        # out over the next hops as a faster or slower clock (at most double, at least half
        # speed) instead of a jump. Lights that move with the beat don't jerk, and the clock
        # never runs backwards over a beat (which fired that beat twice).
        self.period += (self.period_t - self.period) * 0.05
        step = 1.0 / self.period
        adj = max(-0.5 * step, min(step, self._phase_adj * 0.1))
        self._phase_adj -= adj
        self.phase += step + adj
        if self.phase >= 1.0:
            self.phase -= 1.0
        # the beat is *predicted*: fire it `lead_s` early so the light lands on the beat
        # after processing and WLED latency
        lp = (self.phase + self.lead_s * HOP_RATE / self.period) % 1.0
        if lp < self._lp_prev - 0.5:
            self.beat_count += 1
            if not self.silent:
                ev["beat"] = True
                self._bar_evidence()
                if (self.beat_count - self.bar_offset) % 4 == 0:
                    ev["downbeat"] = True
        self._lp_prev = lp
        self.out_phase = lp


        # ---- structure / sections
        a_s, a_l = _ema_coef(0.6), _ema_coef(10.0)
        bass_db = 10 * math.log10(float(e[self.bass_idx].sum()) + 1e-10)
        if not self.silent:
            self.e_short += (total_db - self.e_short) * a_s
            self.e_long += (total_db - self.e_long) * a_l
            self.b_short += (bass_db - self.b_short) * a_s
            self.b_long += (bass_db - self.b_long) * a_l
        rel = self.e_short - self.e_long
        self.intensity += (max(0.0, min(1.0, 0.5 + rel / 10.0)) - self.intensity) * 0.05
        self.int_hist.append(self.intensity)
        self._update_section()
        if not self.silent:
            tre_db = 10 * math.log10(float(e[self.treble_idx].sum()) + 1e-10)
            self._update_part(total_db, tre_db)

        self.raw_ring[:, :-1] = self.raw_ring[:, 1:]
        self.raw_ring[:, -1] = (total_db, bass_db) if not self.silent else (-100.0, -100.0)
        if self.recorder is not None:      # song learning: keep every hop
            flags = (1 if s_on else 0) | (2 if s_kick else 0) | (4 if s_sn else 0) | (8 if s_hh else 0)
            self.recorder.push(self.bands_n, self.volume, flux_all, flux_kick, flags, s_kick,
                               total_db if not self.silent else -100.0, bass_db if not self.silent else -100.0,
                               *(self._tone if not self.silent else (0, 1)))

        # ---- tonal features
        cp = np.bincount(self.chroma_pc, weights=power[self.chroma_bins], minlength=12)
        m = cp.max()
        if m > 0 and not self.silent:
            self.chroma += (cp / m - self.chroma) * 0.06
            self._bchroma += cp / m
            self._bchroma_n += 1
        psum = power.sum() + 1e-12
        cen = float((self.freqs * power).sum() / psum)
        cen_n = max(0.0, min(1.0, math.log2(max(cen, 100) / 100) / math.log2(80)))
        self.centroid += (cen_n - self.centroid) * 0.05

        # ---- slow stats (heuristic genre fallback)
        if not self.silent and self.hops % 10 == 0:
            st = self.stat
            k = 0.01  # ~10 s
            while self._onsets_1s and self.t - self._onsets_1s[0] > 1.0:
                self._onsets_1s.popleft()
            st["onset_rate"] += (len(self._onsets_1s) - st["onset_rate"]) * k
            br = float(e[self.bass_idx].sum() / (e.sum() + 1e-12))
            st["bass_ratio"] += (br - st["bass_ratio"]) * k
            st["centroid"] += (self.centroid - st["centroid"]) * k
            fp = power[self.flat_bins] + 1e-12
            flat = float(np.exp(np.mean(np.log(fp))) / np.mean(fp))
            st["flatness"] += (flat - st["flatness"]) * k
            self.loud_hist.append(total_db)
            if len(self.loud_hist) > 50:
                st["dyn"] += (float(np.std(np.fromiter(self.loud_hist, float))) - st["dyn"]) * k
            st["beat_conf"] += (self.beat_conf - st["beat_conf"]) * k
            st["bpm"] = self.bpm

    def _bar_evidence(self):
        """At each beat: weigh where the "1" is. Kicks alone can't tell in four-on-the-floor
        music (a kick on every beat), so snares (2 and 4), chord / bass-note changes and
        the starts of song parts count too."""
        n = self.beat_count
        for a in (self.bar_acc, self.bar_snare, self.bar_harm, self.bar_jump):
            a *= 0.985
        self._beat_hops.append(self.hops)
        # harmony: did the notes change at the start of the beat that just ended?
        if self._bchroma_n:
            c = self._bchroma / self._bchroma_n
            if self._prev_bchroma is not None:
                pc = self._prev_bchroma
                cos = float(c @ pc / (np.linalg.norm(c) * np.linalg.norm(pc) + 1e-9))
                self.bar_harm[(n - 1) % 4] += max(0.0, 1.0 - cos) * 2.0
            self._prev_bchroma = c
        self._bchroma[:] = 0
        self._bchroma_n = 0
        # song parts start on a "1": a big raw-loudness jump at the start of the last beat
        bh = list(self._beat_hops)
        if len(bh) >= 6 and self.hops - bh[-6] < 600:
            r = self.raw_ring[0]
            after = r[bh[-2] - self.hops - 1:].mean() if bh[-2] < self.hops else r[-1]
            before = r[bh[-6] - self.hops - 1:bh[-2] - self.hops - 1].mean()
            if before > -90 and abs(after - before) >= 5.0:
                self.bar_jump[(n - 1) % 4] += 3.0
                self.phrase_start = n - 1              # a new part: the phrase count restarts
        score = self.bar_acc - 0.7 * self.bar_snare + self.bar_harm + self.bar_jump
        best = int(np.argmax(score))
        margin = 0.15 * (float(np.abs(score).max()) + 1e-3)
        if best != self.bar_offset and score[best] > score[self.bar_offset] + margin:
            self.bar_offset = best

    def align_downbeat(self):
        """The song map says: this is the "1". Trust it (learned song or placed preview)."""
        k = (self.beat_count + (1 if self.out_phase > 0.5 else 0)) % 4
        if k != self.bar_offset:
            self.bar_offset = k
        top = float(max(self.bar_acc.max(), self.bar_harm.max(), self.bar_jump.max(), 1.0))
        self.bar_jump[k] = max(self.bar_jump[k], 2.0 * top)

    def seed_tempo(self, bpm: float):
        """Start the beat tracker at a known tempo (from the song preview)."""
        if 50 <= bpm <= 210:
            self.period = self.period_t = 60.0 * HOP_RATE / bpm
            self.cand, self.cand_n = None, 0

    @property
    def bpm(self) -> float:
        return 60.0 * HOP_RATE / self.period

    def _estimate_tempo(self):
        o = self.oenv.astype(np.float64)
        # remove slow trend
        kernel = np.ones(16) / 16
        o = np.maximum(0.0, o - np.convolve(o, kernel, mode="same"))
        if o.sum() < 1e-6:
            self.beat_conf *= 0.9
            return
        n = len(o)
        f = np.fft.rfft(o - o.mean(), 2 * n)
        ac = np.fft.irfft(f * np.conj(f))[:n]
        if ac[0] <= 0:
            return
        ac = ac / ac[0]
        lo, hi = 30, 100   # 200 .. 60 BPM
        lags = np.arange(lo, hi + 1)
        score = ac[lags].copy()
        dbl = lags * 2
        score += 0.5 * np.where(dbl < n, ac[np.minimum(dbl, n - 1)], 0)
        bpm = 6000.0 / lags
        prior = np.exp(-0.5 * (np.log2(bpm / 120.0) / 0.9) ** 2)
        score *= prior
        i = int(np.argmax(score))
        L = float(lags[i])
        if 0 < i < len(lags) - 1:   # parabolic refinement
            a, b, c = score[i - 1], score[i], score[i + 1]
            den = a - 2 * b + c
            if abs(den) > 1e-9:
                L += 0.5 * (a - c) / den
        conf = float(max(0.0, ac[int(round(L))]))
        self.beat_conf += (conf - self.beat_conf) * 0.3
        # hits follow the tracked beat once it is clearly there and go back to raw kicks only
        # when it is clearly gone: around one threshold they would swap timing back and forth
        if self.beat_conf > (0.30 if self.beat_lock else 0.42):
            self.beat_lock = True
        elif self.beat_conf < 0.30:
            self.beat_lock = False

        # tempo smoothing with octave tolerance and a confirmation counter
        rel = L / self.period_t
        if abs(rel - 1) < 0.06:
            self.period_t += (L - self.period_t) * 0.25
            self.cand_n = 0
        elif abs(rel - 2) < 0.08 or abs(rel - 0.5) < 0.04:
            pass   # octave error: keep current tempo
        else:
            if self.cand is not None and abs(L / self.cand - 1) < 0.06:
                self.cand_n += 1
                self.cand = 0.5 * (self.cand + L)
            else:
                self.cand, self.cand_n = L, 1
            if self.cand_n >= 3 and conf > 0.12:
                self.period_t = self.cand
                self.cand_n = 0

        # beat phase via comb filter over the last few beats
        P = self.period_t
        nphase = int(round(P))
        ks = np.arange(8)
        w = 0.85 ** ks
        best, best_s = 0, -1.0
        for ph in range(nphase):
            idx = (n - 1 - ph - ks * P).round().astype(int)
            idx = idx[idx >= 0]
            sc = float((o[idx] * w[: len(idx)]).sum())
            if sc > best_s:
                best, best_s = ph, sc
        target = best / P        # fraction of a beat elapsed since the last beat
        d = ((target - (self.phase + self._phase_adj) + 0.5) % 1.0) - 0.5   # against where the clock is heading
        self._phase_adj += 0.3 * d

    def new_song(self):
        self.e_song = self.t_song = None
        self.part = "verse"
        self.part_t = self.t
        self.part_score_t = 0.0
        self.song_t0 = self.t

    def _update_part(self, total_db: float, tre_db: float):
        """Verse vs chorus: the 3 s loudness and cymbal energy compared with
        the song's own running average, with hysteresis and a minimum dwell."""
        a_m = _ema_coef(3.0)
        self.e_mid += (total_db - self.e_mid) * a_m
        self.t_mid += (tre_db - self.t_mid) * a_m
        if self.e_song is None:
            if self.t - self.song_t0 < 3.0:
                return
            self.e_song, self.t_song = self.e_mid, self.t_mid
        a_song = _ema_coef(45.0)
        self.e_song += (self.e_mid - self.e_song) * a_song
        self.t_song += (self.t_mid - self.t_song) * a_song
        score = 0.65 * (self.e_mid - self.e_song) + 0.35 * (self.t_mid - self.t_song)
        dwell = self.t - self.part_t
        if self.part == "verse":
            self.part_score_t = self.part_score_t + 0.01 if score > 1.3 else 0.0
            if self.part_score_t > 1.5 and dwell > 6.0:
                self.part, self.part_t, self.part_score_t = "chorus", self.t, 0.0
        else:
            self.part_score_t = self.part_score_t + 0.01 if score < -0.2 else 0.0
            if self.part_score_t > 2.5 and dwell > 6.0:
                self.part, self.part_t, self.part_score_t = "verse", self.t, 0.0

    def _update_section(self):
        t = self.t
        prev = self.section
        if self.silent:
            sec = "quiet"
        else:
            bass_low = self.b_short < self.b_long - 7.0
            self.low_bass_t = self.low_bass_t + 0.01 if bass_low else 0.0
            sec = prev if prev not in ("quiet",) else "normal"
            if prev in ("breakdown", "build"):
                # rising intensity while the bass is still out = build-up
                if len(self.int_hist) > 150:
                    rise = self.int_hist[-1] - self.int_hist[-150]
                    if rise > 0.12 and prev == "breakdown" and t - self.section_t > 2.0:
                        sec = "build"
                if self.b_short > self.b_long - 1.0 and t - self.section_t > 2.0:
                    sec = "drop"
                    self._events["drop"] = True
            elif prev == "drop":
                if t - self.section_t > 12.0:
                    sec = "normal"
                if self.low_bass_t > 1.5:
                    sec = "breakdown"
            else:
                if self.low_bass_t > 1.5:
                    sec = "breakdown"
                elif self.intensity < 0.25:
                    sec = "normal"
        if sec != prev:
            self.section = sec
            self.section_t = t

    # ---------------------------------------------------------------- output
    def snapshot(self) -> Features:
        ev = self._events
        self._events = self._new_events()
        b = self.bands_s
        f = Features(
            t=self.t, silent=self.silent, volume=float(self.volume), level_db=self.level_db,
            bands=b.copy(), bands_fast=self.bands_n.copy(),
            bass=float(b[self.bass_idx].mean()) if len(self.bass_idx) else 0.0,
            mid=float(b[self.mid_idx].mean()) if len(self.mid_idx) else 0.0,
            treble=float(b[self.treble_idx].mean()) if len(self.treble_idx) else 0.0,
            bpm=self.bpm, beat_conf=float(self.beat_conf), beat_lock=self.beat_lock, beat_phase=float(self.out_phase),
            beat_count=self.beat_count, bar_beat=(self.beat_count - self.bar_offset) % 4,
            phrase_bar=((self.beat_count - self.phrase_start) // 4) % 8,
            intensity=float(self.intensity), section=self.section,
            section_age=self.t - self.section_t,
            part=self.part, part_age=self.t - self.part_t, song_age=self.t - self.song_t0,
            chroma=self.chroma.copy(), centroid=float(self.centroid), **ev,
        )
        return f
