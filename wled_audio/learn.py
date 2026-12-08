"""Song learning: the first play teaches RAVE the song, later plays are predictive.

First play
    The analyzer hands every 10 ms hop to a Recorder (spectrum, volume, onset
    flux and kick/snare/hi-hat hits). All AI genre checks of the song are kept.
After the song
    analyze() looks at the whole song at once, so unlike the live analysis it
    can look ahead: a dynamic-programming beat tracker gives an exact beat grid,
    bass energy picks the downbeats, and bar-level energy/bass curves give the
    song structure (intro / verse / chorus / breakdown / build-up / drop), all
    snapped to bars. The genre is decided from *all* checks of the song.
Next plays
    SongSync locks onto the position in the song (Windows media position from
    Spotify as a hint, refined by matching the live onset curve against the
    stored one to ~10 ms). The engine then plays the learned show slightly
    ahead of time (auto lag compensation), so beats and drops land exactly.
"""
from __future__ import annotations

import json
import math
import os
import threading
import time
import zlib

import numpy as np
from collections import deque

from .analysis import BAND_FALL, HOP_RATE, NB, TONE_DELAY, Features

SONG_DIR = os.path.join(os.environ.get("APPDATA", os.path.expanduser("~")), "WLEDAudio", "songs")
INDEX_FILE = os.path.join(SONG_DIR, "index.json")
MAX_HOPS = HOP_RATE * 60 * 15          # 15 minutes
VERSION = 1


def song_file(key: str) -> str:
    return os.path.join(SONG_DIR, f"{zlib.crc32(key.encode('utf-8')):08x}.npz")


# ============================================================================= recording
class Recorder:
    def __init__(self, key: str, title: str, pos0: float, duration: float = 0.0):
        self.key, self.title, self.pos0 = key, title, max(0.0, pos0)
        self.duration = duration          # full song length from the player (0 = unknown)
        self.n = 0
        self.bands = np.zeros((MAX_HOPS, NB), np.uint8)
        self.vol = np.zeros(MAX_HOPS, np.uint8)
        self.flux = np.zeros(MAX_HOPS, np.float16)
        self.fkick = np.zeros(MAX_HOPS, np.float16)
        self.flags = np.zeros(MAX_HOPS, np.uint8)
        self.kstr = np.zeros(MAX_HOPS, np.uint8)
        self.ldb = np.zeros(MAX_HOPS, np.float16)    # raw loudness (dB, no auto-gain)
        self.bdb = np.zeros(MAX_HOPS, np.float16)    # raw bass level (dB)
        self.tone = np.zeros(MAX_HOPS, np.uint8)     # the note that leads the music (MIDI number)
        self.tclr = np.zeros(MAX_HOPS, np.uint8)     # how clearly (0 = not heard)
        self.started = time.time()
        self.aborted = ""
        self.sr = 0                       # mono audio for the offline beat tracker (int16 chunks)
        self._audio: list[np.ndarray] = []
        self._audio_n = 0

    def push_audio(self, chunk: np.ndarray, sr: int):
        if self._audio_n >= MAX_HOPS * (sr // HOP_RATE):
            return
        self.sr = sr
        self._audio.append(np.clip(chunk * 32767.0, -32768, 32767).astype(np.int16))
        self._audio_n += len(chunk)

    def audio(self) -> np.ndarray:
        if not self._audio:
            return np.zeros(0, np.float32)
        return np.concatenate(self._audio).astype(np.float32) / 32767.0

    def push(self, bands, vol, flux, fkick, flags, kstr, ldb=-100.0, bdb=-100.0, tone=0, tclr=0):
        i = self.n
        if i >= MAX_HOPS:
            return
        if i >= TONE_DELAY:                # the note comes out of a longer window: it belongs to a moment ago
            self.tone[i - TONE_DELAY] = tone
            self.tclr[i - TONE_DELAY] = tclr
        self.bands[i] = np.clip(bands * 255, 0, 255)
        self.vol[i] = min(255, int(vol * 255))
        self.flux[i] = flux
        self.fkick[i] = fkick
        self.flags[i] = flags
        self.kstr[i] = min(255, int(kstr * 255))
        self.ldb[i] = ldb
        self.bdb[i] = bdb
        self.n = i + 1

    def realign(self, hops: int):
        """Shift the recording onto the song's timeline: +hops = the recording fell behind
        (a gap in the audio stream): repeat the last hop; -hops = it ran ahead: drop hops."""
        if hops > 0:
            k = min(hops, MAX_HOPS - self.n)
            if k <= 0 or self.n == 0:
                return
            i = self.n - 1
            for arr in (self.bands, self.vol, self.flux, self.fkick, self.flags, self.kstr, self.ldb, self.bdb,
                        self.tone, self.tclr):
                arr[self.n:self.n + k] = arr[i]
            self.flags[self.n:self.n + k] = 0          # no fake hits in the filler
            self.n += k
            if self.sr:
                self._audio.append(np.zeros(k * (self.sr // HOP_RATE), np.int16))
                self._audio_n += k * (self.sr // HOP_RATE)
        elif hops < 0:
            k = min(-hops, self.n)
            self.n -= k
            if self.sr and self._audio:
                cut = k * (self.sr // HOP_RATE)
                while cut > 0 and self._audio:
                    last = self._audio[-1]
                    if len(last) <= cut:
                        cut -= len(last)
                        self._audio_n -= len(last)
                        self._audio.pop()
                    else:
                        self._audio[-1] = last[:-cut]
                        self._audio_n -= cut
                        cut = 0

    @property
    def seconds(self) -> float:
        return self.n / HOP_RATE

    def song_time(self) -> float:
        return self.pos0 + self.seconds


# ============================================================================= analysis
def _pct(x: np.ndarray) -> np.ndarray:
    """Rank-percentile of every value within the song (0..1)."""
    if len(x) < 2:
        return np.full(len(x), 0.5)
    order = np.argsort(np.argsort(x))
    return order / (len(x) - 1)


def _tempo(o: np.ndarray) -> float:
    n = len(o)
    f = np.fft.rfft(o - o.mean(), 2 * n)
    ac = np.fft.irfft(f * np.conj(f))[:n]
    ac /= ac[0] + 1e-9
    lags = np.arange(30, 101)
    score = ac[lags] + 0.5 * ac[np.minimum(lags * 2, n - 1)]
    score *= np.exp(-0.5 * (np.log2(6000.0 / lags / 120.0) / 0.9) ** 2)
    i = int(np.argmax(score))
    L = float(lags[i])
    if 0 < i < len(lags) - 1:
        a, b, c = score[i - 1], score[i], score[i + 1]
        den = a - 2 * b + c
        if abs(den) > 1e-9:
            L += 0.5 * (a - c) / den
    return L


def _beats_dp(o: np.ndarray, period: float, tightness: float = 300.0) -> np.ndarray:
    """Ellis-style dynamic-programming beat tracker (frames)."""
    n = len(o)
    local = o / (o.std() + 1e-9)
    lo, hi = max(1, int(round(period * 0.5))), int(round(period * 2.0))
    prange = np.arange(-hi, -lo + 1)
    txcost = -tightness * np.log(-prange / period) ** 2
    score = local.copy()
    back = np.full(n, -1, np.int64)
    for t in range(hi, n):
        cand = score[t + prange] + txcost
        k = int(np.argmax(cand))
        score[t] = local[t] + cand[k]
        back[t] = t + prange[k]
    tail = max(hi, n - int(period * 2))
    t = tail + int(np.argmax(score[tail:]))
    beats = []
    while t >= 0:
        beats.append(t)
        t = back[t]
    return np.array(beats[::-1], np.int64)


def _kick_phase_fix(b: np.ndarray, kick: np.ndarray, period: float) -> np.ndarray:
    """Where the kicks clearly land halfway between the model's beats (it followed the
    hi-hats), move those beats onto the kicks. Judged per 16-beat window, conservatively."""
    n = len(kick)
    half = int(round(period / 2))

    def energy(fr):
        fr = np.clip(fr, 0, n - 1)
        lo, hi = np.clip(fr - 4, 0, n), np.clip(fr + 5, 0, n)
        return np.array([kick[x:y].max() if y > x else 0.0 for x, y in zip(lo, hi)])

    on, off = energy(b), energy(b + half)
    shift = np.zeros(len(b), bool)
    floor = 0.05 * float(np.percentile(kick, 99.5) + 1e-9)
    for s0 in range(0, len(b), 4):
        sl = slice(max(0, s0 - 6), min(len(b), s0 + 10))
        e_on, e_off = on[sl].mean(), off[sl].mean()
        if e_off > 2.5 * e_on and e_off > floor:
            shift[s0:s0 + 4] = True
    if not shift.any():
        return b
    out = b.copy()
    out[shift] += half
    out = np.unique(out[(out >= 0) & (out < n)])
    keep = np.concatenate([[True], np.diff(out) > 0.55 * period])  # no doubles at the joins
    return out[keep]


def _model_grid(rec: Recorder, n: int):
    """Beats + downbeats (hop frames) from Beat This! on the recorded audio, or None."""
    if not rec.sr or rec._audio_n < rec.sr * 8:
        return None
    try:
        from .beats import TRACKER
        if not TRACKER.available:
            return None
        bs, down_l = TRACKER.track_raw(rec.audio(), rec.sr)
    except Exception:
        return None
    bs = bs[(bs >= 0) & (bs * HOP_RATE < n)]
    if len(bs) < 8:
        return None
    b = np.round(bs * HOP_RATE).astype(np.int64)
    k = min(8, len(b) - 1)
    period = float(np.median((b[k:] - b[:-k]) / k))       # robust to the 50 fps frame grid
    if not 25 <= period <= 130:
        return None
    b = _kick_phase_fix(b, rec.fkick[:n].astype(np.float32), period)
    return b, (b / HOP_RATE, down_l), period


def analyze(rec: Recorder, bass_idx, treble_idx, genre_results: list, online: dict | None = None) -> dict:
    n = rec.n
    bands = rec.bands[:n].astype(np.float32) / 255.0
    vol = rec.vol[:n].astype(np.float32) / 255.0
    env = 0.5 * rec.flux[:n].astype(np.float32) + 0.5 * rec.fkick[:n].astype(np.float32)
    o = np.maximum(0.0, env - np.convolve(env, np.ones(32) / 32, mode="same"))

    grid = _model_grid(rec, n)              # Beat This!: real beats and bar lines
    if grid is not None:
        beats, model_downbeats, period = grid
    else:
        model_downbeats = None
        period = _tempo(o)
        beats = _beats_dp(o, period)
    bass = bands[:, bass_idx].mean(axis=1)
    treble = bands[:, treble_idx].mean(axis=1)
    if len(beats) < 8:                      # no pulse (ambient...): 2 s pseudo-bars
        beats = np.arange(0, n, HOP_RATE // 2)
    # downbeats: musical changes (loudness / bass) happen on bar lines, so pick the
    # beat phase whose beats line up with the biggest changes; bass on beats breaks ties
    ldb_all = rec.ldb[:n].astype(np.float64)
    bdb_all = rec.bdb[:n].astype(np.float64)
    w = max(10, int(period))

    def novelty(x):
        cs = np.concatenate([[0.0], np.cumsum(np.maximum(x, -90.0))])
        t = np.clip(beats, w, n - w)
        return np.abs((cs[t + w] - cs[t]) - (cs[t] - cs[t - w])) / w

    nov = novelty(ldb_all) + novelty(bdb_all)
    be = bass[np.clip(beats, 0, n - 1)]
    score = [(nov[k::4].sum() / (nov.sum() + 1e-9)) + 0.1 * (be[k::4].mean() if len(be[k::4]) else 0)
             for k in range(4)]
    phase = int(np.argmax(score))
    meter = 4
    if model_downbeats is None:
        downbeats = beats[phase::4]
    else:
        # Beat This's downbeat guess + where the song's loudness / bass change (parts start
        # on a "1"), smoothed to a steady meter
        from .beats import bar_lines
        bs, down_l = model_downbeats
        ref = np.percentile(nov, 95) + 1e-9
        di, meter = bar_lines(bs, down_l, extra=4.0 * np.clip(nov / ref, 0.0, 1.0) - 1.0)
        downbeats = beats[di]
    if len(downbeats) < 2 or downbeats[0] > 0:
        downbeats = np.concatenate([[0], downbeats])
    bar_edges = np.concatenate([downbeats, [n]])
    nb = len(bar_edges) - 1

    def bar_mean(x):
        return np.array([x[bar_edges[i]:max(bar_edges[i] + 1, bar_edges[i + 1])].mean() for i in range(nb)])

    ldb = rec.ldb[:n].astype(np.float32)
    bdb = rec.bdb[:n].astype(np.float32)
    Lb, Bb = bar_mean(ldb), bar_mean(bdb)
    E, B = _pct(Lb), _pct(Bb)
    live_bars = Lb > -90                          # bars that are not silent
    Lmed = float(np.median(Lb[live_bars])) if live_bars.any() else -30.0
    Bmed = float(np.median(Bb[live_bars])) if live_bars.any() else -30.0
    # the song's normal bass level: the bars that *have* bass (a long breakdown, or a 30 s
    # preview that is half breakdown, would drag a plain median down into the breakdown)
    Bref = float(np.percentile(Bb[live_bars], 75)) - 2.0 if live_bars.any() else Bmed
    roles = np.array(["verse"] * nb, dtype=object)
    # breakdown: the bass drops out (well below the song's normal bass), loud pads or not
    bd = Bb < Bref - 9.0
    # chorus: the louder of two loudness groups among the normal (bass-carrying) bars
    mix = Lb + 0.5 * Bb
    norm = live_bars & ~bd
    if norm.sum() >= 4:
        x = np.clip(mix[norm], *np.percentile(mix[norm], [5, 95]))   # one odd bar can't skew it
        lo, hi = float(x.min()), float(x.max())
        for _ in range(12):                       # 1-D two-cluster k-means
            mid = 0.5 * (lo + hi)
            a, b = x[x < mid], x[x >= mid]
            if len(a) == 0 or len(b) == 0:
                break
            lo, hi = float(a.mean()), float(b.mean())
        if hi - lo >= 2.5:
            roles[norm & (mix >= 0.5 * (lo + hi))] = "chorus"
    roles[bd] = "breakdown"
    # intro: the quiet opening bars (clearly below the song's normal loudness)
    for i in range(min(nb, 16)):
        if Lb[i] >= Lmed - 8.0:
            break
        roles[i] = "intro"
    # smoothing: a part lasts at least 2 bars; shorter runs join the part before them.
    # (Not fixed 4-bar groups: one odd bar early in the grid would shift every group
    # and smear real part changes.)
    first = int(np.argmax(roles != "intro")) if (roles != "intro").any() else nb
    for _ in range(2):
        i = first
        while i < nb:
            j = i
            while j < nb and roles[j] == roles[i]:
                j += 1
            if j - i < 2:
                roles[i:j] = roles[i - 1] if i > first else (roles[j] if j < nb else roles[i])
            i = j
    # drops: bass comes back hard after a breakdown; build-up = rising end of that breakdown
    drops = []
    i = first
    while i < nb:
        if roles[i] == "breakdown":
            j = i
            while j < nb and roles[j] == "breakdown":
                j += 1
            if j < nb and Bb[j] >= Bref - 4.0 and j - i >= 2:
                k = j
                while k < nb and k - j < 16 and Bb[k] >= Bref - 6.0:
                    roles[k] = "drop"
                    k += 1
                # snap the drop to the exact beat where the bass slams back in
                cand = beats[(beats >= bar_edges[j] - 4 * period) & (beats <= bar_edges[j] + 4 * period)]
                if len(cand):
                    cs = np.concatenate([[0.0], np.cumsum(np.maximum(bdb_all, -90.0))])
                    c = np.clip(cand, w, n - w)
                    rise = (cs[c + w] - cs[c]) - (cs[c] - cs[c - w])
                    drop_at = int(cand[int(np.argmax(rise))])
                else:
                    drop_at = int(bar_edges[j])
                drops.append(drop_at)
                seg = E[i:j]
                if len(seg) >= 4 and seg[len(seg) // 2:].mean() > seg[: len(seg) // 2].mean() + 0.05:
                    roles[j - min(4, len(seg) // 2):j] = "build"
                i = k
                continue
            i = j
        else:
            i += 1
    sections = []
    for b in range(nb):
        t0, t1 = bar_edges[b] / HOP_RATE, bar_edges[b + 1] / HOP_RATE
        if sections and sections[-1][2] == roles[b]:
            sections[-1][1] = t1
        else:
            sections.append([t0, t1, str(roles[b])])
    # move each drop section's start to its exact (beat-snapped) drop time
    for d in drops:
        td = d / HOP_RATE
        for si, sec in enumerate(sections):
            if sec[2] == "drop" and abs(sec[0] - td) < 4 * period / HOP_RATE:
                sec[0] = td
                if si > 0:
                    sections[si - 1][1] = td
                break

    # song-relative intensity per hop (3 s smoothed loudness percentile)
    sm = np.convolve(ldb, np.ones(300) / 300, mode="same")
    inten = (_pct(sm[::10]).repeat(10)[:n] * 255).astype(np.uint8)
    if len(inten) < n:
        inten = np.pad(inten, (0, n - len(inten)), mode="edge")

    # genre from every check of the whole song
    acc, wsum, en, va = {}, 0.0, 0.0, 0.0
    for scores, music_p, speech_p, energy, valence in genre_results:
        w = max(0.0, music_p - 0.5 * speech_p)
        if w <= 0:
            continue
        for g, v in scores.items():
            acc[g] = acc.get(g, 0.0) + w * v
        en += w * energy
        va += w * valence
        wsum += w
    genre, gscores = None, {}
    if wsum > 0:
        gscores = {g: v / wsum for g, v in acc.items()}
        en, va = en / wsum, va / wsum
    if online:                                   # what the artist is counts most
        keys = set(gscores) | set(online)
        gscores = {g: 0.75 * online.get(g, 0.0) + (0.25 if gscores else 0.0) * gscores.get(g, 0.0) for g in keys}
    if gscores:
        genre = max(gscores, key=gscores.get)

    meta = dict(version=VERSION, key=rec.key, title=rec.title, pos0=rec.pos0, seconds=rec.seconds,
                duration=rec.duration,
                bpm=60.0 * HOP_RATE / period, sections=sections, drops=[d / HOP_RATE for d in drops],
                genre=genre, genre_scores=gscores, energy=en, valence=va, checks=len(genre_results),
                beat_model="beat_this" if model_downbeats is not None else "dp",
                beats_per_bar=int(meter),
                learned_at=time.time())
    try:                                         # movements + colour groups + accents
        meta.update(compute_movements(rec.bands[:n], rec.flags[:n], inten, env, downbeats / HOP_RATE))
    except Exception:
        meta.update(movements=[], accents=[], groups={})
    arrays = dict(bands=rec.bands[:n], vol=rec.vol[:n], env=env.astype(np.float16), flags=rec.flags[:n],
                  kstr=rec.kstr[:n], inten=inten, beats=(beats / HOP_RATE).astype(np.float32),
                  downbeats=(downbeats / HOP_RATE).astype(np.float32))
    if rec.tclr[:n].any():
        arrays.update(tone=rec.tone[:n], tclr=rec.tclr[:n])
    return dict(meta=meta, arrays=arrays)


# ============================================================================= stored song
class LearnedSong:
    def __init__(self, path: str):
        z = np.load(path, allow_pickle=False)
        self.meta = json.loads(str(z["meta"]))
        self.bands = z["bands"]
        self.vol = z["vol"]
        self.env = z["env"].astype(np.float32)
        self.flags = z["flags"]
        self.kstr = z["kstr"]
        self.inten = z["inten"]
        self.path = path
        self.tone = z["tone"] if "tone" in z.files else None      # the leading note per hop (songs learned
        self.tclr = z["tclr"] if "tclr" in z.files else None      # before this existed get it on a later play)
        self.pos0 = float(self.meta["pos0"])
        self.beats = z["beats"].astype(np.float64) + self.pos0
        self.downbeats = z["downbeats"].astype(np.float64) + self.pos0
        self.sections = [(a + self.pos0, b + self.pos0, r) for a, b, r in self.meta["sections"]]
        self.drops = np.array([d + self.pos0 for d in self.meta["drops"]])
        self.n = len(self.vol)
        self.end = self.pos0 + self.n / HOP_RATE
        self.genre = self.meta.get("genre")
        if "movements" not in self.meta:              # songs learned before movements existed
            try:
                mv = compute_movements(z["bands"], self.flags, self.inten, self.env, z["downbeats"])
                self.meta.update(mv)
            except Exception:
                self.meta.update(movements=[], accents=[], groups={})
        self.movements = [(a + self.pos0, b + self.pos0, g, s) for a, b, g, s in self.meta["movements"]]
        self.accents = np.array([a + self.pos0 for a in self.meta["accents"]])
        self.groups = {int(k): v for k, v in self.meta.get("groups", {}).items()}

    def covers(self, t: float) -> bool:
        return self.pos0 <= t < self.end - 0.05

    def peak_at(self, t: float):
        """(n, total): t lies in the song's n-th high point (a chorus or drop; a drop that
        runs on into a chorus is one) out of `total`. (0, total) outside the high points."""
        peaks = getattr(self, "_peaks", None)
        if peaks is None:
            peaks = []
            for a, b, r in self.sections:
                if r in ("chorus", "drop"):
                    if peaks and a - peaks[-1][1] < 0.5:
                        peaks[-1][1] = b
                    else:
                        peaks.append([a, b])
            self._peaks = peaks
        for i, (a, b) in enumerate(peaks):
            if a <= t < b:
                return i + 1, len(peaks)
        return 0, len(peaks)

    def movement_at(self, t: float):
        """(group id, boundary sharpness) of the movement playing at t, or (-1, 0)."""
        for a, b, g, s in self.movements:
            if a <= t < b:
                return g, s
        return -1, 0.0

    def role_at(self, t: float):
        for a, b, r in self.sections:
            if a <= t < b:
                return r, t - a
        return "verse", 0.0

    def part_at(self, t: float):
        """(seconds left, length, next role, next length) of the part playing at t; -1 / "" where unknown."""
        for i, (a, b, r) in enumerate(self.sections):
            if a <= t < b:
                if i + 1 < len(self.sections):
                    na, nb, nr = self.sections[i + 1]
                    return b - t, b - a, nr, nb - na
                return b - t, b - a, "", -1.0
        return -1.0, -1.0, "", -1.0


def compute_movements(bands_u8, flags, inten_u8, env, downbeats_s) -> dict:
    """Split the song into movements and give similar movements the same colour group.

    * Abrupt changes: Foote novelty on a bar-level self-similarity matrix of the
      sound's character (spectral shape, onset / kick / snare / hi-hat density,
      loudness). Peaks start a new movement; movements that sound alike share a group.
    * Gradual changes: a long movement whose loudness/brightness climbs (or falls)
      steadily is split into stages along that ramp, so the colours travel with it.
    * Accents: bars clearly louder than their neighbours.
    Returns {"movements": [[t0, t1, group, sharpness]], "accents": [t], "groups": {g: info}}.
    """
    n = len(inten_u8)
    if n < HOP_RATE * 20:
        return dict(movements=[], accents=[], groups={})
    bands = bands_u8.astype(np.float32) / 255.0
    inten = inten_u8.astype(np.float32) / 255.0
    edges = np.unique(np.concatenate([[0], np.asarray(downbeats_s) * HOP_RATE, [n]]).astype(int))
    edges = edges[(edges >= 0) & (edges <= n)]
    if len(edges) < 12:                                    # no usable bars: 2 s blocks
        edges = np.arange(0, n + 1, 2 * HOP_RATE)
    nb = len(edges) - 1

    def per_bar(x):
        return np.array([x[edges[i]:max(edges[i] + 1, edges[i + 1])].mean(axis=0) for i in range(nb)])

    shape = per_bar(bands)
    shape = shape / (shape.sum(axis=1, keepdims=True) + 1e-6)
    hi = per_bar(bands[:, 17:].mean(axis=1))
    rate = lambda bit: per_bar(((flags & bit) > 0).astype(np.float32)) * HOP_RATE
    loud = per_bar(inten)
    F = np.column_stack([shape * 4, rate(1), rate(2), rate(4), rate(8), loud * 2, per_bar(env), hi * 2])
    F = (F - F.mean(0)) / (F.std(0) + 1e-6)
    F[:, :24] *= 0.35                                      # 24 shape dims shouldn't dominate
    Fs = np.array([F[max(0, i - 1):i + 2].mean(0) for i in range(nb)])
    D = np.sqrt(((Fs[:, None, :] - Fs[None, :, :]) ** 2).sum(-1))
    K = 3
    nov = np.zeros(nb)
    for i in range(K, nb - K):
        nov[i] = D[i - K:i, i:i + K].mean() - 0.5 * (D[i - K:i, i - K:i].mean() + D[i:i + K, i:i + K].mean())
    thr = nov.mean() + 0.4 * nov.std()
    bounds = [0]
    for i in range(K, nb - K):
        if nov[i] >= thr and nov[i] == nov[max(0, i - 2):i + 3].max() and i - bounds[-1] >= 3:
            bounds.append(i)
    bounds.append(nb)
    segs = [(bounds[k], bounds[k + 1]) for k in range(len(bounds) - 1)]

    # group movements that sound alike (a returning verse gets its colour back):
    # agglomerative clustering, then merge the closest groups until at most 6 remain
    cent = [F[s:e].mean(0) for s, e in segs]
    size = [e - s for s, e in segs]
    dd = [np.linalg.norm(cent[i] - cent[j]) for i in range(len(cent)) for j in range(i + 1, len(cent))]
    tau = float(np.median(dd)) * 0.5 if dd else 1.0
    clusters = [[i] for i in range(len(segs))]

    def ccent(c):
        w = np.array([size[i] for i in c], np.float64)
        return (np.array([cent[i] for i in c]) * w[:, None]).sum(0) / w.sum()

    while len(clusters) > 1:
        cc = [ccent(c) for c in clusters]
        best, bi, bj = 1e9, 0, 1
        for i in range(len(clusters)):
            for j in range(i + 1, len(clusters)):
                d = np.linalg.norm(cc[i] - cc[j])
                if d < best:
                    best, bi, bj = d, i, j
        if best >= tau and len(clusters) <= 6:
            break
        clusters[bi] += clusters.pop(bj)
    # number groups in order of first appearance
    order = sorted(range(len(clusters)), key=lambda k: min(clusters[k]))
    gid = [0] * len(segs)
    for new_id, k in enumerate(order):
        for i in clusters[k]:
            gid[i] = new_id
    # how sudden a boundary is, relative to this song's typical change (not its single biggest)
    bn = [nov[k] for k in bounds[1:-1]]
    nref = max(float(np.median(bn)) if bn else nov.max(), 1e-6)
    nmax = nref * 1.6

    # long movements with a real, steady ramp in loudness/brightness: colour journey in stages
    out, groups = [], {}
    ramp_ids = {}
    next_g = len(clusters)
    for (s, e), g in zip(segs, gid):
        sharp = float(min(1.0, max(0.0, nov[s] / nmax))) if s > 0 else 0.0
        lv = loud[s:e] + 0.5 * hi[s:e]
        level = np.convolve(np.pad(lv, (4, 4), mode="edge"), np.ones(9) / 9, mode="valid")
        trend = np.corrcoef(np.arange(len(level)), level)[0, 1] if len(level) > 2 else 0.0
        rng = level.max() - level.min()
        if e - s >= 16 and rng >= 0.3 and abs(trend) >= 0.6:
            nst = int(min(4, max(2, np.ceil(rng / 0.15))))
            lo_, step = level.min(), rng / nst
            stage, start, st = 0 if trend > 0 else nst - 1, s, []
            for i in range(s + 1, e):
                x = (level[i - s] - lo_) / step
                want = int(np.clip(np.floor(x), 0, nst - 1))
                # hysteresis + minimum stage length; journeys only move forward
                forward = want > stage if trend > 0 else want < stage
                if forward and abs(x - (stage + 0.5)) > 0.85 and i - start >= 8:
                    st.append((start, i, stage))
                    start, stage = i, want
            st.append((start, e, stage))
            for k, (a, b, lvl) in enumerate(st):
                key = (g, lvl)
                if key not in ramp_ids:
                    ramp_ids[key] = next_g
                    groups[next_g] = dict(base=g, stage=int(lvl), stages=nst, loud=float(loud[a:b].mean()), ramp=True)
                    next_g += 1
                out.append([edges[a] / HOP_RATE, edges[b] / HOP_RATE, ramp_ids[key], sharp if k == 0 else 0.15])
        else:
            info = groups.setdefault(g, dict(base=g, stage=0, stages=1, loud=0.0, bars=0, ramp=False))
            info["loud"] = (info["loud"] * info["bars"] + float(loud[s:e].sum())) / (info["bars"] + (e - s))
            info["bars"] += e - s
            out.append([edges[s] / HOP_RATE, edges[e] / HOP_RATE, g, sharp])
    merged = []
    for m in out:
        if merged and merged[-1][2] == m[2]:
            merged[-1][1] = m[1]
        else:
            merged.append(m)
    used = {m[2] for m in merged}
    groups = {k: v for k, v in groups.items() if k in used}

    # accents: bars clearly louder than the bars around them
    accents, last = [], -99
    for i in range(nb):
        around = np.median(loud[max(0, i - 4):i + 5])
        if loud[i] > 0.45 and loud[i] - around > 0.12 and i - last >= 4:
            accents.append(edges[i] / HOP_RATE)
            last = i
    return dict(movements=merged, accents=accents, groups={str(k): v for k, v in groups.items()})


def save_song(result: dict):
    os.makedirs(SONG_DIR, exist_ok=True)
    meta, arr = result["meta"], result["arrays"]
    path = song_file(meta["key"])
    tmp = path + ".tmp.npz"
    np.savez_compressed(tmp, meta=np.array(json.dumps(meta)), **arr)
    os.replace(tmp, path)


class ToneCatcher:
    """A song learned before the leading note was stored gets it on a later play: while the
    song is locked, every hop's note goes to its place in the song, and the file gets them
    when the song is over. A song can fill up over several plays."""
    MIN_NEW = 20 * HOP_RATE            # worth saving from this much newly heard

    def __init__(self, song: "LearnedSong"):
        self.song = song
        self.tone = np.zeros(song.n, np.uint8) if song.tone is None else np.array(song.tone[:song.n], np.uint8)
        self.tclr = np.zeros(song.n, np.uint8) if song.tclr is None else np.array(song.tclr[:song.n], np.uint8)
        self.new = 0
        self._hop = -1
        self._off = None

    @staticmethod
    def wanted(song: "LearnedSong") -> bool:
        return song.tclr is None or np.count_nonzero(song.tclr) < 0.9 * song.n

    def push(self, log, song_t: float):
        """log: the analyzer's (hop number, note, how clear) of its last hops; song_t: where in
        the song the newest of them was heard."""
        if not log:
            return
        newest = log[-1][0]
        off = int(round((song_t - self.song.pos0) * HOP_RATE)) - 1 - TONE_DELAY - newest
        if self._off is not None and abs(off - self._off) <= 3:
            off = self._off                # the same stretch of audio: hop after hop, no holes or doubles
        self._off = off
        for hop, note, clr in reversed(log):
            if hop <= self._hop or hop > newest:
                break
            i = hop + off
            if 0 <= i < len(self.tone) and self.tclr[i] == 0:
                self.tone[i], self.tclr[i] = note, max(1, clr)
                self.new += 1
        self._hop = newest

    def save(self) -> bool:
        if self.new < self.MIN_NEW:
            return False
        sg = self.song
        with np.load(sg.path, allow_pickle=False) as z:
            meta = json.loads(str(z["meta"]))
            arr = {k: z[k] for k in z.files if k != "meta"}
        if meta.get("key") != sg.meta.get("key") or len(arr["vol"]) != len(self.tone):
            return False                   # the song was learned anew in the meantime
        arr.update(tone=self.tone, tclr=self.tclr)
        save_song(dict(meta=meta, arrays=arr))
        self.new = 0
        return True


# ============================================================================= sync
def _ncc(stored: np.ndarray, live: np.ndarray) -> np.ndarray:
    """Normalised cross-correlation of live against every offset in stored (empty when it
    doesn't fit)."""
    from scipy.signal import fftconvolve
    L = len(live)
    if len(stored) < L:
        return np.zeros(0)
    lz = (live - live.mean()) / (live.std() + 1e-9)
    c = fftconvolve(stored, lz[::-1], mode="valid")
    cs = np.concatenate([[0.0], np.cumsum(stored)])
    cs2 = np.concatenate([[0.0], np.cumsum(stored * stored)])
    mean = (cs[L:] - cs[:-L]) / L
    var = np.maximum((cs2[L:] - cs2[:-L]) / L - mean * mean, 1e-9)
    return c / (L * np.sqrt(var))


def _smooth(x: np.ndarray) -> np.ndarray:
    """The onset curve blurred over ~50 ms for matching. The live analyzer's 10 ms frames never
    fall where the stored song's did, and in loud, dense music (distorted guitars, a wall of
    drums) a few ms of offset decorrelates the spiky raw curves: the right place matched at only
    0.4 to 0.5. Blurred, it matches at 0.65 or more at any offset."""
    w = np.hanning(7)[1:-1]
    return np.convolve(np.asarray(x, np.float64), w / w.sum(), mode="same")


def _match(stored: np.ndarray, live: np.ndarray):
    """(offset, correlation) of the best place of live in stored."""
    r = _ncc(stored, live)
    if not len(r):
        return 0, 0.0
    i = int(np.argmax(r))
    return i, float(r[i])


class SongSync:
    """Song clock for a learned song.

    With a player position (Spotify reports it with exact timestamps, smooth to ~1 ms)
    the clock IS the player position plus a small constant offset; matching the live
    audio against the stored song only fine-tunes that offset (median of recent
    matches). Without a player position the audio match anchors the clock.
    Either way a big disagreement (wrong repeat of a riff, or a seek) is accepted
    only after several matches in a row agree, so the clock never jitters or jumps
    on a single bad match."""

    WIN = 500          # 5 s of live onset curve
    NEAR = 12          # +-0.12 s around the clock: "where we are", not a jump
    MARGIN = 0.06      # how much better a match elsewhere must be than the clock's own spot
    NEED_HERE = 0.4    # correlation that confirms the clock's own spot
    HOLD = 0.15        # how much better a match elsewhere must be than a confirmed clock spot

    def __init__(self, song: LearnedSong, started: float | None = None):
        self.song = song
        self.env = _smooth(song.env)   # what the live curve is matched against (see _smooth)
        self.started = started         # when this song started playing (None: at the first update)
        self.media = None              # (player position, perf time) of the latest sample
        self.playing = True
        self.offset = 0.0              # song time minus player position
        self.offsets = deque(maxlen=9)
        self.anchor_t = None           # audio-only clock (no player position)
        self.anchor_wall = 0.0
        self.conf = 0.0
        self.err_ms = None
        self.last_try = 0.0
        self.pending = None
        self.pending_n = 0
        self.pending_r = 0.0
        self.first = None              # first audio-only lock candidate (t, wall) awaiting confirmation
        self.n_updates = 0
        self._stall = False
        vol = getattr(song, "vol", None)
        self._vol_quiet = max(8.0, 0.3 * float(np.median(vol))) if vol is not None and len(vol) else 1e9

    def set_media(self, now: float, media_pos, playing: bool):
        self.playing = playing
        self.media = (media_pos, now) if media_pos is not None else None

    def time(self, now: float):
        if self.media is not None:
            pos, wall = self.media
            return pos + ((now - wall) if self.playing else 0.0) + self.offset
        if self.anchor_t is None:
            return None
        return self.anchor_t + ((now - self.anchor_wall) if self.playing else 0.0)

    @property
    def locked(self) -> bool:
        if self.media is not None:
            return True                # the player position is a reliable clock on its own
        return self.anchor_t is not None and self.conf >= 0.5

    def freeze(self, now: float):
        """Playback paused (audio-only clock): song time stands still."""
        if self.anchor_t is not None and self.media is None:
            self.anchor_t = self.anchor_t + (now - self.anchor_wall) if self.playing else self.anchor_t
            self.anchor_wall = now

    def stalled(self, now: float, quiet: float) -> bool:
        """Audio-only clock: silence where the song isn't quiet means the player stalls (a browser
        buffering, or paused without saying so): the clock goes back to where the silence began
        and waits there. A real break in the song is quiet in the learned song too."""
        if quiet < 0.15 or self.anchor_t is None:
            self._stall = False
            return False
        if self._stall:
            return True
        t0 = self.time(now) - quiet                    # where the silence began
        i = int((t0 - self.song.pos0) * HOP_RATE)
        v = self.song.vol[max(0, i - 20):max(0, i + 30)]
        if not len(v) or float(v.mean()) < self._vol_quiet:
            return False
        self.anchor_t, self.anchor_wall, self._stall = t0, now, True
        return True

    def update(self, now: float, live_env: np.ndarray, media_pos=None):
        if now - self.last_try < 0.5:
            return
        self.last_try = now
        if self.started is None:
            self.started = now
        if now - self.started < self.WIN / HOP_RATE + 0.3:
            return                     # the live window still holds the previous song (or the ad before this one)
        L = self.WIN
        raw = live_env[-L:]
        if raw.std() < 1e-3 or np.count_nonzero(raw) < 300:     # need >= 3 s of real audio
            return
        live = _smooth(live_env[-(L + 4):])[-L:]
        self.n_updates += 1
        st = self.env
        cur = self.time(now)
        if cur is None:                                    # first lock, audio only: two agreeing matches
            # a video plays from its start: near "time since the title changed" is where to look first
            # (a song that loops one bar matches every repeat about as well)
            prior = None
            if self.started is not None and self.started > -1e8:
                prior = int(round((now - self.started - self.song.pos0) * HOP_RATE)) - L
            off, r, need = self._far(st, live, None, prior=prior)
            if r < need:
                self._miss()
                return
            t_end = self.song.pos0 + (off + L) / HOP_RATE
            if self.first is not None and abs(t_end - (self.first[0] + (now - self.first[1]))) < 0.1:
                self.anchor_t, self.anchor_wall = t_end, now
                self.conf = min(1.0, r + 0.2)
                self.first = None
            else:
                self.first = (t_end, now)
            return
        # local search around the clock
        span = 60 if self.conf >= 0.6 else 150             # +-0.6 s once settled, +-1.5 s before
        centre = int(round((cur - self.song.pos0) * HOP_RATE)) - L
        a = max(0, centre - span)
        b = min(len(st), centre + span + L)
        off, r, at_clock = centre, 0.0, False
        if b - a >= L + 10:                                # (else the clock is outside the song)
            rc = _ncc(st[a:b], live)
            i = int(np.argmax(rc))
            off, r = i + a, float(rc[i])
            # a fast steady beat, or a riff repeating every bar, matches one beat or bar away
            # nearly as well as in the right place: the clock's own spot wins unless the other
            # one is clearly better
            ci = centre - a
            lo, hi = max(0, ci - self.NEAR), min(len(rc), ci + self.NEAR + 1)
            if lo < hi:
                j = lo + int(np.argmax(rc[lo:hi]))
                if rc[j] >= self.NEED_HERE and rc[j] >= r - self.MARGIN:
                    off, r = j + a, float(rc[j])
            at_clock = abs(off - centre) <= self.NEAR
        # right where the clock says is believable on less: loud, dense music (distorted guitars,
        # a wall of drums) matches its own recording at only 0.4 to 0.5 in places
        need = self.NEED_HERE if at_clock else 0.5
        # the whole song: without a player position every time (a wrong repeat, an ad or a
        # buffering stall leaves the clock somewhere else), with one when the clock's spot fails
        if self.media is None or r < need or not at_clock:
            # in sync, leaving needs a strong match, not only one that stands out: for a moment the
            # right place can match poorly while a part that comes back later matches fairly
            goff, gr, gneed = self._far(st, live, cur, strict=self.conf >= 0.5)
            g_end = self.song.pos0 + (goff + L) / HOP_RATE
            # over a fair match at the clock only when clearly better (a chorus comes back)
            better = gr > r + (self.HOLD if r >= need and at_clock else self.MARGIN)
            if gr >= gneed and abs(g_end - cur) >= 0.25 and better:
                self._propose(g_end - cur, cur, now, gr)
                if r < need:
                    self._miss()
                return
        if r < need:
            self._miss()
            return
        t_end = self.song.pos0 + (off + L) / HOP_RATE
        d = t_end - cur
        if abs(d) < 0.25:                                  # agrees: fine-tune smoothly
            if self.media is not None:
                self.offsets.append(self.offset + d)
                self.offset = float(np.median(self.offsets))
            else:
                self.anchor_t, self.anchor_wall = cur + 0.25 * d, now
            self.err_ms = d * 1000
            # a jump waiting for its third agreeing match is only called off by an at least
            # as good match here (a weak one at a wrong repeat must not keep the clock there)
            if self.pending is None or r >= self.pending_r - self.MARGIN:
                self.pending, self.pending_n = None, 0
        else:                                              # big disagreement: wait for agreement
            self._propose(d, cur, now, r)
        self.conf = 0.7 * self.conf + 0.3 * min(1.0, r + 0.2)

    def _far(self, st: np.ndarray, live: np.ndarray, cur, strict: bool = False, prior: int | None = None):
        """(offset, correlation, correlation needed) of the best place of live in the whole song.
        Anywhere in the song a match needs strong evidence: a high correlation, or a fair one in a
        place that stands out from every other (dense music never matches high, but its right
        place is still unique; a repeating riff or chorus matches well in several places).
        With a player position, a spot within a few seconds of it is believable on less (a
        browser's position runs on through a buffering stall; a recording may start a bit
        differently).
        strict: only a high correlation will do. prior: the offset where we probably are; a match
        within 1.5 s of it is taken when about as good as the best one anywhere."""
        rc = _ncc(st, live)
        if not len(rc):
            return 0, 0.0, 1.0
        i = int(np.argmax(rc))
        rest = rc[np.abs(np.arange(len(rc)) - i) > 2 * HOP_RATE]
        out = float(rc[i] - np.percentile(rest, 99.9)) if len(rest) > 10 * HOP_RATE else 0.0
        need = 0.45 if out >= 0.15 and not strict else 0.62
        if prior is not None:
            lo, hi = max(0, prior - 150), min(len(rc), prior + 151)
            if lo < hi:
                j = lo + int(np.argmax(rc[lo:hi]))
                if rc[j] >= max(0.45, rc[i] - 0.1):
                    return j, float(rc[j]), 0.45
        if rc[i] >= need or cur is None or self.media is None:
            return i, float(rc[i]), need
        centre = int(round((cur - self.song.pos0) * HOP_RATE)) - self.WIN
        lo, hi = max(0, centre - 5 * HOP_RATE), min(len(rc), centre + 5 * HOP_RATE + 1)
        if lo >= hi:
            return i, float(rc[i]), need
        j = lo + int(np.argmax(rc[lo:hi]))
        # ...but a bar repeat sits there too: only when it is clearly better than the clock's own
        # spot (in a quieter passage the right spot can dip under the bar for a moment)
        c0, c1 = max(0, centre - self.NEAR), min(len(rc), centre + self.NEAR + 1)
        here = float(rc[c0:c1].max()) if c0 < c1 else -1.0
        return j, float(rc[j]), max(0.5, here + 0.15)

    def _propose(self, d: float, cur: float, now: float, r: float = 0.0):
        """A jump of d seconds is accepted only when three matches in a row agree on it."""
        if self.pending is not None and abs(d - self.pending) < 0.1:
            self.pending_n += 1
            self.pending = 0.5 * (self.pending + d)
            self.pending_r = min(self.pending_r, r)
        else:
            self.pending, self.pending_n, self.pending_r = d, 1, r
        if self.pending_n >= 3:
            if self.media is not None:
                self.offset += self.pending
                self.offsets.clear()
                self.offsets.append(self.offset)
            else:
                self.anchor_t, self.anchor_wall = cur + self.pending, now
                self.conf = max(self.conf, min(1.0, self.pending_r + 0.2))
            self.err_ms = None
            self.pending, self.pending_n = None, 0

    def _miss(self):
        self.conf *= 0.85


# ============================================================================= engine facade
class SongLearner:
    """Owns recording, the learned-song library and live sync for the engine."""

    def __init__(self):
        self.rec: Recorder | None = None
        self.song: LearnedSong | None = None
        self.sync: SongSync | None = None
        self.key = ""
        self.status = ""
        self.analyzing = 0
        self.preview = None            # PreviewSong (30 s pre-listened fragment), placed once heard
        self.preview_sync: SongSync | None = None
        self._pv_try = 0.0
        self._pv_cand = None
        self._song_t0 = None
        self._prev_t = None
        self._bs = np.zeros(NB, np.float32)
        self._vol = 0.0
        self.lock = threading.Lock()
        self._learn_ctx = None         # (title, analyzer, duration, started) for a late recording start
        self._last_d = None            # last offset between the player's position and the recording
        self._threads: list[threading.Thread] = []
        self.full_status = ""          # whole-song pre-learn progress / why it didn't work
        self.tones: ToneCatcher | None = None   # adds the leading notes to a song learned without them
        self._analyzer = None

    # ---- library
    @staticmethod
    def count() -> int:
        try:
            return len([f for f in os.listdir(SONG_DIR) if f.endswith(".npz") and ".tmp" not in f])
        except OSError:
            return 0

    @staticmethod
    def forget_all():
        try:
            for f in os.listdir(SONG_DIR):
                if f.endswith(".npz"):
                    os.remove(os.path.join(SONG_DIR, f))
        except OSError:
            pass

    def load(self, key: str):
        p = song_file(key)
        if not key or not os.path.exists(p):
            return None
        try:
            s = LearnedSong(p)
            return s if s.meta.get("version") == VERSION and s.meta.get("key") == key else None
        except Exception:
            return None

    # ---- song lifecycle
    @property
    def learning(self) -> bool:
        """This song is (still) to be learned: not known yet, or only partly."""
        return self._learn_ctx is not None

    def adopt(self, key: str, analyzer) -> bool:
        """The song was learned in the background (whole-song pre-learn) while it plays:
        switch to the learned show now and stop recording it live."""
        if key != self.key:
            return False
        sg = self.load(key)
        if sg is None:
            return False
        self.song, self.sync = sg, SongSync(sg, self._song_t0)
        self.preview, self.preview_sync, self._pv_cand = None, None, None
        self.rec, self._learn_ctx = None, None
        if analyzer is not None:
            analyzer.recorder = None
        self.status = f"learned ahead: {sg.meta.get('title', '')}"
        return True

    def start_song(self, key, title, media_pos, analyzer, learn_enabled: bool, duration: float = 0.0):
        self.save_tones()
        self.key = key
        self.full_status = ""
        self.preview, self.preview_sync, self._pv_cand = None, None, None
        self._song_t0 = None                      # set on the first tick (same clock as the engine)
        self.song = self.load(key)
        self._analyzer = analyzer
        analyzer.tone_on = False
        if self.song is not None and ToneCatcher.wanted(self.song):
            self.tones = ToneCatcher(self.song)
            analyzer.tone_on = True
        self.sync = SongSync(self.song) if self.song else None
        self._prev_t = None
        self.rec = None
        analyzer.recorder = None
        # learn when unknown, or when the stored recording missed the start / was short
        if learn_enabled and key:
            sg = self.song
            partial = sg is not None and (
                sg.pos0 > 5.0 or sg.meta["seconds"] < 60
                or (sg.meta.get("duration", 0) > 0 and sg.end < sg.meta["duration"] - 10))   # stopped early
            if sg is None or partial:
                dur = duration or (sg.meta.get("duration", 0) if sg else 0)
                self._learn_ctx = (title, analyzer, dur, time.time())
                self._last_d = None
                pos0 = media_pos if media_pos is not None else 0.0
                if pos0 < 5.0:
                    self.rec = Recorder(key, title, pos0, dur)
                    analyzer.recorder = self.rec
                else:
                    # the player may still report the previous track's position for a moment:
                    # check_recording starts the recording once the new track's position is in
                    self.status = "waiting for the song's position to start learning"
            else:
                self._learn_ctx = None
        else:
            self._learn_ctx = None

    def finish_song(self, analyzer, genre_results, bass_idx, treble_idx, online=None):
        rec, self.rec = self.rec, None
        analyzer.recorder = None
        if rec is None or rec.aborted or rec.seconds < 40:
            return
        old = self.load(rec.key)
        if old is not None and old.meta["seconds"] >= rec.seconds and old.pos0 <= rec.pos0:
            return                              # we already know more of this song

        def work():
            try:
                save_song(analyze(rec, bass_idx, treble_idx, list(genre_results), online))
                self.status = f"learned: {rec.title}"
            except Exception as e:
                self.status = f"learning failed: {e}"
            finally:
                self.analyzing -= 1
        self.analyzing += 1
        th = threading.Thread(target=work, daemon=True)
        self._threads = [t for t in self._threads if t.is_alive()] + [th]
        th.start()

    def save_tones(self):
        """The song is over (or the app closes): keep the notes heard during this play."""
        tc, self.tones = self.tones, None
        if self._analyzer is not None:
            self._analyzer.tone_on = False
        if tc is None or tc.new < tc.MIN_NEW:
            return

        def work():
            try:
                if tc.save():
                    self.status = f"notes added: {tc.song.meta.get('title', '')}"
            except Exception:
                pass
        th = threading.Thread(target=work, daemon=True)
        self._threads = [t for t in self._threads if t.is_alive()] + [th]
        th.start()

    def wait_saved(self, timeout: float = 20.0):
        """Let songs that are still being analysed finish saving (called when the app closes)."""
        end = time.time() + timeout
        for th in list(self._threads):
            th.join(max(0.0, end - time.time()))

    def check_recording(self, media_pos, playing):
        """Keep the recording on the song's timeline.
        * A seek (the player's position jumps) stops it: that recording no longer matches.
        * A slow difference (a gap in the audio stream, a quiet start without audio data)
          is corrected by padding / trimming the recording, instead of throwing it away.
        * A recording that couldn't start at the song change (stale position) starts here."""
        if media_pos is None or not playing:
            return
        r = self.rec
        ctx = self._learn_ctx
        if r is None:
            if ctx is not None and media_pos < 4.0 and time.time() - ctx[3] < 8.0:
                title, analyzer, dur, _ = ctx
                self.rec = Recorder(self.key, title, media_pos, dur)
                analyzer.recorder = self.rec
                self.status = ""
                self._last_d = None
            return
        d = media_pos - r.song_time()
        last, self._last_d = self._last_d, d
        if last is not None and abs(d - last) > 2.5 and r.seconds > 3:
            r.aborted = "seek"
            self.rec = None
            self._learn_ctx = None
            if ctx is not None:
                ctx[1].recorder = None
            self.status = "skipped within the song: learning stops for this play"
            return
        if abs(d) > 0.08:                                   # creep back onto the timeline
            r.realign(int(round(d * HOP_RATE)))
            self._last_d = media_pos - r.song_time()

    # ---- live
    def set_preview(self, pv):
        """The pre-listened preview arrived (analysed off the 30 s clip)."""
        if self.song is None:
            self.preview, self.preview_sync, self._pv_cand = pv, None, None

    def _locate_preview(self, now, live_env, media_pos, raw=None):
        """Listen for the previewed part; two agreeing matches place it in the song."""
        pv = self.preview
        if now - self._pv_try < 0.5:
            return
        self._pv_try = now
        L = SongSync.WIN
        raw_env = live_env[-L:]
        if raw_env.std() < 1e-3 or np.count_nonzero(raw_env) < 300:
            return
        # blurred, like SongSync: raw, the right place matched at 0.7 in only half the windows
        # (the live frames never fall where the preview's did); blurred in 9 out of 10, while
        # other songs stay under 0.65
        if getattr(pv, "env_s", None) is None:
            pv.env_s = _smooth(pv.env)
        live = _smooth(live_env[-(L + 4):])[-L:]
        # repeating loops match in many places; only a matched window that spans one of the
        # preview's landmarks (a real change in the music) tells us where we are
        off, r = _match(pv.env_s, live)
        if r < 0.7:
            return
        lm = getattr(pv, "landmarks", np.array([], int))
        if len(lm):
            ok = False
            for k, idx in enumerate(lm):
                if not (off + HOP_RATE <= idx <= off + L - HOP_RATE):
                    continue
                if raw is None:
                    ok = True
                    break
                ch, want = pv.landmark_info[k]
                li = idx - off                            # index inside the live window
                x = raw[ch, -L:].astype(np.float64)
                got = x[li:li + HOP_RATE].mean() - x[li - HOP_RATE:li].mean()
                if np.sign(got) == np.sign(want) and abs(got) >= max(3.0, 0.5 * abs(want)):
                    ok = True                             # the same change happens live: a real landmark
                    break
            if not ok:
                return
        elif off > 10 * HOP_RATE:                        # no landmarks: only trust its first seconds
            return
        song_now = media_pos if media_pos is not None else now - self._song_t0
        p0 = song_now - (off + L) / HOP_RATE
        dur = float(pv.meta.get("duration") or 0)
        if p0 < -0.5 or (dur > 0 and p0 + pv.n / HOP_RATE > dur + 2):
            return                                       # the part cannot sit there in this song
        if pv.placed and p0 < pv.end - 1.0:
            return                                       # a repeat comes after the previous pass
        if self._pv_cand is not None and abs(p0 - self._pv_cand) < 0.12:
            self._pv_cand = None
            pv.set_pos0(p0)
            sy = SongSync(pv, started=-1e9)
            if media_pos is None:
                sy.anchor_t, sy.anchor_wall, sy.conf = song_now, now, 1.0
            self.preview_sync = sy
        else:
            self._pv_cand = p0

    def tick(self, now, live_env, media_pos, playing, raw=None, quiet_hops: int = 0):
        """quiet_hops: how long the live audio has been silent (analyzer hops)."""
        if self._song_t0 is None:
            self._song_t0 = now - (media_pos or 0.0)
        if self.sync is None and self.preview is not None:
            if not self.preview.placed:
                if playing:
                    self._locate_preview(now, live_env, media_pos, raw)
            else:
                ps = self.preview_sync
                ps.set_media(now, media_pos, playing)
                t = ps.time(now)
                if not playing:
                    ps.freeze(now)
                elif self.preview.covers(t if t is not None else -1.0):   # fine-tune inside the part
                    ps.update(now, live_env, media_pos)
                elif t is not None and t > self.preview.end + 1.0:
                    self._locate_preview(now, live_env, media_pos, raw)  # wait for it to come around again
            return
        if self.sync is None:
            return
        stalled = playing and media_pos is None and self.sync.stalled(now, quiet_hops / HOP_RATE)
        self.sync.set_media(now, media_pos, playing and not stalled)
        if not playing or stalled:
            self.sync.freeze(now)
            return
        self.sync.update(now, live_env, media_pos)
        if self.tones is not None and self._analyzer is not None and self.sync.locked:
            self.tones.push(self._analyzer.tone_log, self.sync.time(now))

    def features(self, f: Features, now: float, dt: float, lead: float, idx) -> Features:
        """Replace the live features with the learned map at song time + lead."""
        sg, sy = self.song, self.sync
        if sg is None and self.preview is not None and self.preview.placed:
            sg, sy = self.preview, self.preview_sync          # pre-listened part of a new song
        # paused: the song clock stands still. Playing the map there would repeat that one
        # moment (and its kick or hi-hat) on every frame; the live audio says what is true: silence
        if sg is None or sy is None or not sy.locked or not sy.playing:
            self._prev_t = None
            return f
        t = sy.time(now) + lead
        if not sg.covers(t):
            self._prev_t = None
            return f
        tp = self._prev_t if self._prev_t is not None and 0 <= t - self._prev_t < 0.25 else t - dt
        self._prev_t = t
        i1 = min(sg.n - 1, int((t - sg.pos0) * HOP_RATE))
        i0 = max(0, min(i1, int((tp - sg.pos0) * HOP_RATE) + 1))
        fl = int(np.bitwise_or.reduce(sg.flags[i0:i1 + 1])) if i1 >= i0 else int(sg.flags[i1])
        raw = sg.bands[i1].astype(np.float32) / 255.0
        # like the live analyzer (which smooths every 10 ms hop): attack on the loudest hop since
        # the last frame, so a kick between two frames isn't missed
        peak = (sg.bands[i0:i1 + 1].max(axis=0) if i1 >= i0 else sg.bands[i1]).astype(np.float32) / 255.0
        k = 1.0 - (1.0 - BAND_FALL) ** (dt * HOP_RATE)
        self._bs = np.where(peak > self._bs, self._bs + (peak - self._bs) * 0.7, self._bs + (raw - self._bs) * k)
        # the stored volume is already the live-smoothed volume: use it as is (no second smoothing)
        self._vol = float((sg.vol[i0:i1 + 1].max() if i1 >= i0 else sg.vol[i1]) / 255.0)
        bi = np.searchsorted(sg.beats, t)
        beat = bool(np.any((sg.beats > tp) & (sg.beats <= t)))
        if 0 < bi < len(sg.beats):
            b0, b1 = sg.beats[bi - 1], sg.beats[bi]
            phase, bpm = (t - b0) / max(1e-3, b1 - b0), 60.0 / max(1e-3, b1 - b0)
        else:
            phase, bpm = 0.0, sg.meta["bpm"]
        drop = bool(len(sg.drops) and np.any((sg.drops > tp) & (sg.drops <= t)))
        nxt = sg.drops[sg.drops > t]
        role, age = sg.role_at(t)
        section = {"drop": "drop", "breakdown": "breakdown", "build": "build"}.get(role, "normal")
        b = self._bs
        bass_idx, mid_idx, tre_idx = idx
        f.bands, f.bands_fast = b.copy(), raw
        f.bass, f.mid, f.treble = float(b[bass_idx].mean()), float(b[mid_idx].mean()), float(b[tre_idx].mean())
        f.volume = float(self._vol)
        f.onset, f.kick, f.snare, f.hihat = bool(fl & 1), bool(fl & 2), bool(fl & 4), bool(fl & 8)
        f.kick_strength = float(sg.kstr[i0:i1 + 1].max() / 255.0) if i1 >= i0 else 0.0
        f.onset_strength = max(0.6, f.kick_strength) if f.onset else 0.0
        f.beat, f.drop, f.beat_phase, f.bpm, f.beat_conf = beat, drop, float(phase), float(bpm), 1.0
        f.beat_lock = True
        f.beat_count = int(bi)
        dbs = sg.downbeats
        eps = 2e-3                        # downbeats are float32; sections float64: same frame
        f.downbeat = bool(len(dbs) and np.any((dbs > tp + eps) & (dbs <= t + eps)))
        di = int(np.searchsorted(dbs, t)) - 1
        if di >= 0 and 0 < bi < len(sg.beats):
            f.bar_beat = int(np.clip(round((sg.beats[bi - 1] - dbs[di]) / max(1e-3, 60.0 / max(f.bpm, 40.0))), 0, 3))
        # the song-relative loudness rank (0..1) mapped to the live scale the effects are tuned on:
        # loud parts reach the "intense" variants (eighth-note strobes, denser confetti...), quiet
        # parts stay around the live baseline
        f.intensity = 0.3 + 0.7 * sg.inten[i1] / 255.0
        f.section, f.section_age = section, age
        f.part, f.part_age = ("chorus" if role == "chorus" else "verse"), age
        f.role = role
        f.part_left, f.part_len, f.next_role, f.next_len = sg.part_at(t)
        f.drop_in = float(nxt[0] - t) if len(nxt) else -1.0
        f.movement, f.movement_sharp = sg.movement_at(t)
        f.accent = bool(len(sg.accents) and np.any((sg.accents > tp) & (sg.accents <= t)))
        # what comes next (1.5 s ahead): effects can arrive on a hit instead of starting from it
        ahead = sg.flags[i1 + 1:i1 + 151]
        for bit, name in ((2, "kick_in"), (4, "snare_in")):
            hits = np.flatnonzero(ahead & bit)
            setattr(f, name, float(hits[0] + 1) / HOP_RATE if len(hits) else -1.0)
        if sg is self.song and hasattr(sg, "peak_at"):       # only a whole song knows its arc
            f.part_n, f.part_of = sg.peak_at(t)
        f.learned = True
        f.silent = False
        return f

    def describe(self, now: float) -> str:
        return self.pill_status(now)[0]

    def pill_status(self, now: float) -> tuple[str, str]:
        """(short text, state) for the UI's status pill. state: sync, seeking,
        learning, analysing, preview or info ("" text = nothing to show)."""
        pv, pv_state = "", "info"
        if self.song is None and self.preview is not None:
            if self.preview.placed:
                t = self.preview_sync.time(now) if self.preview_sync else None
                live = t is not None and self.preview.covers(t)
                a, b = self.preview.pos0, self.preview.end
                span = f"{int(a // 60)}:{int(a % 60):02d}–{int(b // 60)}:{int(b % 60):02d}"
                pv = f"Previewed {span}" + (" · in sync" if live else "")
                pv_state = "sync" if live else "preview"
            else:
                pv, pv_state = "Pre-listened · waiting for that part", "preview"
        if self.full_status and self.song is None:
            pv = " · ".join(x for x in (pv, self.full_status) if x)
        if self.rec is not None:
            m, s = divmod(int(self.rec.seconds), 60)
            return f"Learning {m}:{s:02d}" + (f" · {pv}" if pv else ""), "learning"
        if self.song is None and self.full_status:
            return pv, pv_state
        if self.song is not None:
            sy = self.sync
            if sy is not None and sy.locked:
                err = f" · ±{abs(sy.err_ms):.0f} ms" if sy.err_ms is not None else ""
                return f"Learned · in sync{err}", "sync"
            return "Learned · finding position…", "seeking"
        if self.analyzing:
            return "Analysing the last song…", "analysing"
        return "", "info"
