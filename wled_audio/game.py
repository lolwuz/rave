"""Pad game: play a learned song on the controller.

A learned song knows where its kicks, snares, hi-hats and other hits are. The game turns them
into notes in lanes that fall towards a line; hit the lane's pad when the note is on the line,
keep it down for a note with a tail. The visualizer draws it over the light wall
(game_view.py); the strip flashes in the lane's colour on every hit.

Modes: pads (four lanes, a lane is how the hit sounds), kit (kick / snare / hi-hat / crash),
keys (five lanes on the keyboard: C D E F G) and duel (two players, bank A against bank B).

Everything here runs on the engine thread, except press() / release() / fire() (any thread:
they wait in a queue with their own time stamp) and what the picture reads.
"""
from __future__ import annotations

import json
import math
import os
import threading
from collections import deque

import numpy as np

from .analysis import F_HI, F_LO, NB
from .learn import HOP_RATE

MAX_LANES = 5
MODES = {
    "pads": dict(name="Pads", lanes=4, players=1, labels=("1", "2", "3", "4")),
    "kit": dict(name="Drum kit", lanes=4, players=1, labels=("KICK", "SNARE", "HI-HAT", "CRASH")),
    "keys": dict(name="Keys", lanes=5, players=1, labels=("C", "D", "E", "F", "G")),
    "duel": dict(name="Two players", lanes=4, players=2, labels=("1", "2", "3", "4")),
}
MODE_KEYS = list(MODES)
KEY_LANES = {0: 0, 2: 1, 4: 2, 5: 3, 7: 4}       # keys mode: the note in its octave -> lane (C D E F G of any octave)
DIFFS = {      # notes per beat at most, notes per second, shortest gap in a lane / between any two (s), seconds a note is on its way
    # chords: how many of the song's strongest hits are two pads at once; holds: how many notes at most are long ones;
    # alone: which other notes make way while a long note is held (all / the lanes next to it / none);
    # hold_max: the longest a long note gets (beats): the notes that make way for it are notes less to tap
    # span: how many pads next to each other the hand needs at a time; bars: how long it stays on them;
    # echo: a note between two beats is on the same pad as the one before it (a double tap), and two notes
    # shortly after each other are never more than one pad apart; in a fast song the notes stay on the beat
    # Easy and Normal are busy but simple to read: a lot to tap, on few pads, in patterns that come back
    "easy": dict(name="Easy", div=1, rate=2.3, gap=0.30, step=0.30, lead=2.3, chords=0.0, holds=0.08, alone="all",
                 hold_max=2.0, span=2, bars=2, echo=False),
    "normal": dict(name="Normal", div=2, rate=3.2, gap=0.20, step=0.15, lead=2.0, chords=0.03, holds=0.10, alone="all",
                   hold_max=2.0, span=3, bars=1, echo=True),
    "hard": dict(name="Hard", div=4, rate=3.4, gap=0.13, step=0.085, lead=1.6, chords=0.16, holds=0.08, alone="none",
                 hold_max=4.0, span=9, bars=1, echo=False),
}
DIFF_KEYS = list(DIFFS)
# what you play: the part of the music the notes are taken from
PARTS = {"auto": "Auto", "tune": "The tune", "drums": "The drums"}
BEAT_STYLES = ("edm", "hiphop")      # music built on its beat: Auto plays its drums, and the tune where one stands out
# how far off a hit may be (seconds), and what it is worth
WINDOWS = ((0.060, "perfect", 100, 1.0), (0.115, "good", 60, 0.75), (0.180, "ok", 30, 0.5))
WIN_MAX = WINDOWS[-1][0]
HOLD_RATE, HOLD_BONUS, HOLD_SLACK = 80.0, 50, 0.3    # points a second while holding, for holding to the end; letting go this early still counts
PENDING, PERFECT, GOOD, OK, MISSED, SKIPPED = range(6)
NO_HOLD, HOLDING, HELD, DROPPED = range(4)
NAMES = {PERFECT: "PERFECT", GOOD: "GOOD", OK: "OK", MISSED: "MISS"}
GRADES = ((0.95, "S"), (0.88, "A"), (0.76, "B"), (0.62, "C"), (0.0, "D"))
# show time: good playing fills a meter; fired, it doubles the points and turns the lights up for as long as it lasts
METER = {PERFECT: 0.022, GOOD: 0.012, OK: 0.004}
METER_HOLD, METER_READY, SHOW_SECONDS = 0.04, 0.5, 14.0     # a long note held; how full it must be to fire; a full meter lasts this long
CALIB_TAPS = 16


def lane_lut(n: int) -> np.ndarray:
    """Where on the show's palette each of n lanes takes its colour."""
    return np.linspace(24, 216, n).astype(int)


def scores_file() -> str:
    return os.path.join(os.environ.get("APPDATA", os.path.expanduser("~")), "WLEDAudio", "scores.json")


class Chart:
    """A song's notes at one difficulty: times (seconds into the song), lanes and what became of them."""

    def __init__(self, key: str, title: str, diff: str, t, lane, bars, end: float, dur=None, big=None,
                 lanes: int = 4, mode: str = "pads", beats=None, sections=None, pitch=None, kind=None, scale=None,
                 led: float = 0.0):
        self.key, self.title, self.diff, self.mode = key, title, diff, mode
        self.lanes = lanes
        self.t = np.asarray(t, np.float64)
        self.lane = np.asarray(lane, np.int8)
        self.dur = np.zeros(len(self.t)) if dur is None else np.asarray(dur, np.float64)   # > 0: a long note, hold the pad
        self.big = np.zeros(len(self.t), bool) if big is None else np.asarray(big, bool)   # the drop: every pad at once
        self.pitch = np.zeros(len(self.t)) if pitch is None else np.asarray(pitch, np.float64)   # the tune's notes (MIDI), 0 = a hit
        self.kind = np.full(len(self.t), 3, np.int8) if kind is None else np.asarray(kind, np.int8)   # kick, snare, hi-hat, other
        self.own_scale = scale is not None                   # the lanes' notes are the song's own
        self.scale = list(scale) if scale is not None else [57, 60, 62, 64, 67]    # a note per lane, for a hit without one
        self.led = float(led)                                # how much of the song the tune leads
        self.state = np.zeros(len(self.t), np.uint8)
        self.hold = np.zeros(len(self.t), np.uint8)          # a long note: being held, held to the end, let go early
        self.held = self.t.copy()                            # song time up to which it was held
        self.max_dur = float(self.dur.max()) if len(self.t) else 0.0
        self.bars = np.asarray(bars, np.float64)             # bar lines, to read the rhythm by
        self.beats = np.asarray(beats if beats is not None else [], np.float64)
        self.sections = list(sections or [])
        self.end = float(end)
        self.lead = DIFFS[diff]["lead"]
        self.by_lane = [np.flatnonzero(self.lane == i) for i in range(MAX_LANES)]

    def fresh(self, key: str = "") -> "Chart":
        """The same notes, not played yet (every player gets their own)."""
        return Chart(key or self.key, self.title, self.diff, self.t, self.lane, self.bars, self.end, self.dur, self.big,
                     self.lanes, self.mode, self.beats, self.sections, self.pitch, self.kind,
                     self.scale if self.own_scale else None, self.led)


def _tune(song, idx, n: int, w: int):
    """The tune at every slot of the chart's grid, from the leading notes learning stored:
    (pitch as a MIDI number or 0, how clear 0..1, a new note starts here). None when the song
    has no notes stored (yet)."""
    tone, tclr = getattr(song, "tone", None), getattr(song, "tclr", None)
    if tone is None or tclr is None:
        return None
    m = min(n, len(tone))
    heard = tclr[:m] > 0
    if heard.sum() < 0.5 * n:
        return None
    thr = max(40.0, float(np.percentile(tclr[:m][heard], 35)))
    span = max(6, min(14, 2 * w + 2))

    def note(a, b):
        a, b = max(0, a), min(m, b)
        if b - a < 4:
            return 0, 0.0
        ok = (tclr[a:b] >= thr) & (tone[a:b] > 0)
        if ok.sum() < max(4, 0.5 * (b - a)):
            return 0, 0.0
        c = np.bincount(tone[a:b][ok])
        p = int(c.argmax())
        if c[p] < 0.6 * ok.sum():
            return 0, 0.0
        return p, float(tclr[a:b][ok].mean()) / 255.0
    pitch, clear, changed = np.zeros(len(idx)), np.zeros(len(idx)), np.zeros(len(idx), bool)
    for j, i in enumerate(idx):
        if 0 <= i < m:
            p, c = note(i + 1, i + 1 + span)
            if p:
                pitch[j], clear[j], changed[j] = p, c, note(i - 2 - span, i - 2)[0] != p
    return pitch, clear, changed


# the song's key, from its leading notes: how much every note of the scale belongs to a major and a
# minor key (Krumhansl and Kessler's key profiles); the lanes play the key's pentatonic scale, five
# notes that sound right with the song and with each other
KEY_MAJOR = np.array([6.35, 2.23, 3.48, 2.33, 4.38, 4.09, 2.52, 5.19, 2.39, 3.66, 2.29, 2.88])
KEY_MINOR = np.array([6.33, 2.68, 3.52, 5.38, 2.60, 3.53, 2.54, 4.75, 3.98, 2.69, 3.34, 3.17])
PENTA = ((0, 2, 4, 7, 9), (0, 3, 5, 7, 10))          # major, minor
SCALE_MIN = 10 * HOP_RATE    # heard notes it takes for a first guess at the key (10 s of song)
SCALE_SURE = 60 * HOP_RATE   # a song stored with this much of them is sure of its key
KEY_SWITCH = 0.05            # while playing, another key takes over only when it fits this much better


def key_fits(tone, tclr):
    """How well each of the 24 keys fits the song (0..11 major, 12..23 minor, from C), or None while
    too little of it has been heard. tone, tclr: the leading note and how clear it was, per hop."""
    tone, tclr = np.asarray(tone), np.asarray(tclr)
    heard = (tclr > 0) & (tone > 0)
    if np.count_nonzero(heard) < SCALE_MIN:
        return None
    ok = heard & (tclr >= max(40.0, float(np.percentile(tclr[heard], 35))))
    if np.count_nonzero(ok) < SCALE_MIN // 4:
        return None
    hist = np.bincount(tone[ok].astype(int) % 12, weights=tclr[ok].astype(np.float64), minlength=12)
    return np.array([float(np.corrcoef(hist, np.roll(prof, t))[0, 1]) for prof in (KEY_MAJOR, KEY_MINOR) for t in range(12)])


def key_scale(key: int) -> list:
    """A note for every lane: the key's pentatonic scale (MIDI, from the tonic up)."""
    tonic = key % 12
    base = 48 + tonic + (12 if 48 + tonic < 55 else 0)
    return [base + o for o in PENTA[key // 12]]


def song_scale(tone, tclr):
    """The lanes' notes for the song's key, or None while it isn't known."""
    fits = key_fits(tone, tclr)
    return None if fits is None else key_scale(int(np.argmax(fits)))


def build_chart(song, diff: str = "normal", mode: str = "pads", part: str = "auto") -> Chart:
    """The notes of a learned song. The same song, difficulty, mode and part always give the same chart.
    part: what is played: the tune, the drums, or (auto) whichever leads each part of the song."""
    cfg = DIFFS[diff]
    nl = MODES[mode]["lanes"]
    kit = mode == "kit"
    beats = np.asarray(song.beats, np.float64)
    title = song.meta.get("title", "").replace(" - Topic", "")     # (a YouTube Music channel name)
    key = song.meta.get("key", "")
    extra = dict(lanes=nl, mode=mode, beats=beats, sections=song.sections)
    if len(beats) < 8:
        return Chart(key, title, diff, [], [], [], song.end, **extra)
    beat = float(np.median(np.diff(beats)))
    div = cfg["div"]
    echo = cfg["echo"]
    if echo and beat / div < 0.19:                            # a fast song: half beats are too quick here
        div = 1
    elif div == 1 and beat / 2 >= 0.32:
        # a slow song on Easy: whole beats alone leave too little to tap, and half beats are still
        # slow here; one between two beats is the same pad again (a double tap)
        div, echo = 2, True
    pos = np.arange(0, len(beats) - 1 + 1e-9, 1.0 / div)
    grid = np.interp(pos, np.arange(len(beats)), beats)
    sub = np.round(pos * div).astype(int) % div               # 0 = on the beat
    slot = float(np.median(np.diff(grid)))
    w = int(max(2, min(6, slot * HOP_RATE * 0.45)))           # frames either side that belong to this slot
    idx = np.round((grid - song.pos0) * HOP_RATE).astype(int)
    fl = song.flags
    n = len(fl)
    at = np.clip(idx, 0, n - 1)
    env = song.env.astype(np.float32)
    bands = song.bands
    kick = np.where(fl & 2, song.kstr.astype(np.float32) / 255.0, 0.0)
    scale = lambda x: x / max(1e-6, float(np.percentile(x[x > 0], 90))) if (x > 0).any() else x
    snare = np.clip(scale(np.where(fl & 4, env, 0.0)), 0, 1.5)
    hat = np.clip(scale(np.where(fl & 8, env, 0.0)), 0, 1.5)
    tone = np.clip(scale(np.where(fl & 1, env, 0.0)), 0, 1.5)

    # (a song without stored notes: what comes up in the middle of the spectrum, where guitars, keys and
    # voices are, stands in for the tune when the tune is what is played)
    hz = np.sqrt(np.geomspace(F_LO, F_HI, NB + 1)[:-1] * np.geomspace(F_LO, F_HI, NB + 1)[1:])
    bm = bands[:, (hz >= 250) & (hz < 2500)].astype(np.float32)
    mflux = np.zeros(n, np.float32)
    mflux[3:] = np.clip(bm[3:] - bm[:-3], 0, None).sum(axis=1)
    mflux = np.maximum(mflux, np.maximum(np.roll(mflux, 1), np.roll(mflux, -1)))
    midhit = np.clip(scale(np.where(fl & 1, mflux, 0.0)), 0, 1.5)

    def layers(ix, ww):
        """What is heard at every slot of a grid: the drums (kick, snare, hi-hat), the tune's
        strength (as heard for sure, and as played when the tune leads) and its pitch."""
        def near(x):                                          # the strongest of it around every slot
            out = np.zeros(len(ix), np.float32)
            for o in range(-ww, ww + 1):
                out = np.maximum(out, x[np.clip(ix + o, 0, n - 1)])
            return out
        dr = np.stack([near(kick) * 1.0, near(snare) * 0.9, near(hat) * 0.5])
        hit = near(tone)
        # the tune: where a new note starts, as far as learning stored the notes (older songs get
        # them the next time they play); without them, a hit that is no drum
        tu = _tune(song, ix, n, ww)
        if tu is not None:
            pt, clear, changed = tu
            ml = (0.45 + 0.55 * clear) * np.where(changed, 0.75 + 0.45 * np.minimum(1.0, hit), 0.5 * np.minimum(1.0, hit)) * (pt > 0)
            wide = ml
        else:
            pt = np.zeros(len(ix))
            ml = hit * 0.55 * (dr[:2].max(axis=0) < 0.3)
            wide = np.maximum(ml, near(midhit) * 0.6 * (1.0 - 0.7 * np.minimum(1.0, dr[0])))
        return dr, ml, wide, pt
    inside = (idx >= 0) & (idx < n)
    drums, mel, mel_wide, pitch = layers(idx, w)
    has_tune = bool((pitch > 0).any())
    # bars, and the part of the song every bar belongs to
    db = np.asarray(song.downbeats, np.float64)
    if len(db) > 2:
        blen = float(np.median(np.diff(db)))
        bl = np.concatenate([db[0] - blen * np.arange(int(max(0.0, db[0] - grid[0]) / blen) + 1, 0, -1), db,
                             db[-1] + blen * np.arange(1, int(max(0.0, grid[-1] - db[-1]) / blen) + 2)])
    else:
        bl = grid[0] + 4.0 * beat * np.arange(int((grid[-1] - grid[0]) / (4.0 * beat)) + 2)
    barof = np.clip(np.searchsorted(bl, grid + 0.02, side="right") - 1, 0, len(bl) - 1)
    first = np.searchsorted(barof, np.arange(len(bl)))        # every bar's first slot
    q = np.arange(len(grid)) - first[barof]                   # where in its bar a slot is
    parts = [(a, g) for a, _b, g, _s in song.movements] or [(a, r) for a, _b, r in song.sections] or [(0.0, 0)]
    starts = np.array([a for a, _ in parts])
    bpart = np.clip(np.searchsorted(starts, bl + 0.05, side="right") - 1, 0, len(parts) - 1)
    b0 = np.searchsorted(bl, starts[bpart] - 0.05)
    bgroup = [parts[p][1] for p in bpart]                      # the kind of part a bar is in
    parity = (np.arange(len(bl)) - b0) % 2
    # one part at a time: every kind of part of the song is led by its drums or by its tune, and the
    # notes are that one; the rest only fills in where the leader leaves room
    led = np.zeros(len(grid), bool)                           # this slot is in a part the tune leads
    style = getattr(song, "genre", None)
    if kit or part == "drums":
        pass
    elif part == "tune" or mode == "keys" or style not in BEAT_STYLES:
        # the tune all the way: what a guitar, a piano or a voice does in this music is what is played.
        # (What learning calls a kick or a snare can't decide this: a piano note sets those off as well,
        # in a piano piece as often as the drums do in a rock song.)
        led[:] = bool((mel_wide > 0).any())
    elif has_tune:
        # music built on its beat: the drums, except in the parts where a tune is heard clearly, more
        # clearly than in the song as a whole (on half beats, so every difficulty plays the same part)
        if div == 2:
            rgrid, rpitch = grid, pitch
        else:
            rgrid = np.interp(np.arange(0, len(beats) - 1 + 1e-9, 0.5), np.arange(len(beats)), beats)
            rslot = float(np.median(np.diff(rgrid)))
            rpitch = layers(np.round((rgrid - song.pos0) * HOP_RATE).astype(int), int(max(2, min(6, rslot * HOP_RATE * 0.45))))[3]
        gid = {g: i for i, g in enumerate(dict.fromkeys(bgroup))}
        bg = np.array([gid[g] for g in bgroup])
        rg = bg[np.clip(np.searchsorted(bl, rgrid + 0.02, side="right") - 1, 0, len(bl) - 1)]
        clear_all = float((rpitch > 0).mean())
        for g in np.unique(rg):
            if float((rpitch[rg == g] > 0).mean()) > clear_all + 0.08:
                led[bg[barof] == g] = True
    kinds = np.vstack([drums * np.where(led, 0.2, 1.0),
                       np.where(led, mel_wide * 1.3, mel * 0.45)])
    best = kinds.max(axis=0)
    raw = (best + 0.3 * np.sort(kinds, axis=0)[-2] + np.where(sub == 0, 0.35, 0.0) * (best > 0)) * inside
    tuned = (pitch > 0) & (kinds.argmax(axis=0) == 3) & (best > 0) & (not kit)       # this note is the tune's
    # the song decides how busy it gets: fewer notes in its quiet parts, more in the big ones
    k = int(4 * HOP_RATE)
    lvl = np.convolve(np.pad(song.inten.astype(np.float32), (k // 2, k // 2), mode="edge"), np.ones(k) / k, mode="valid")[:n]
    p10, p90 = np.percentile(lvl, [10, 90])
    lvl = np.clip((lvl - p10) / max(1.0, p90 - p10), 0.0, 1.0)
    busy = 0.55 + 0.9 * lvl[at]
    score = raw * busy
    want = int(cfg["rate"] * max(1.0, grid[-1] - grid[0]))
    # a riff's rhythm stays whole: bars of the same kind of part share one pattern (the places in the
    # bar where that part hits hardest, on average), so what comes back in the music comes back on the pads
    classes: dict = {}
    for b in range(len(bl)):
        a, e = int(first[b]), int(first[b + 1]) if b + 1 < len(bl) else len(grid)
        if e > a:
            classes.setdefault((bgroup[b], int(parity[b]), e - a), []).append((a, e))
    pats = []
    for bars in classes.values():
        mat = np.stack([raw[a:e] for a, e in bars])
        avg = mat.mean(axis=0)
        order = np.argsort(-avg, kind="stable")
        order = order[avg[order] > 0]
        need = float(np.mean([grid[e - 1] - grid[a] + slot for a, e in bars])) * float(np.mean([busy[a:e].mean() for a, e in bars]))
        pats.append((bars, order, need))
    total = sum(len(bars) * need for bars, _o, need in pats)
    pos_s = score[score > 0]
    stand = float(np.percentile(pos_s, 93)) if len(pos_s) else 9e9          # what stands out is always played

    def pick(f):
        out = []
        for bars, order, need in pats:
            qs = order[:int(need * f + 0.5)]
            for a, _e in bars:
                out.extend(a + qq for qq in qs if raw[a + qq] > 0)
        out = np.union1d(np.array(out, int), np.flatnonzero(score >= stand))
        return out
    f0 = want / max(1e-6, total)
    cand = pick(f0)
    for _ in range(3):                                        # bars that lack a hit of their pattern leave the count short
        if len(cand) >= 0.95 * want or not len(cand):
            break
        f0 *= min(1.6, want / len(cand))
        cand = pick(f0)
    tc = grid[cand]
    bar = barof[cand]
    if kit:
        # a small drum kit: kick, snare, hi-hat, and everything else is the crash
        kd = kinds[:, cand].copy()
        low = bands[at[cand], :6].astype(np.float32).mean(axis=1)
        high = bands[at[cand], 8:].astype(np.float32).mean(axis=1)
        both = (kd[0] > 0) & (kd[1] > 0)                      # heard in the same instant: the louder end decides
        kd[1][both & (low > high * 1.15)] *= 0.5
        kd[0][both & ~(low > high * 1.15)] *= 0.5
        lane_c = kd.argmax(axis=0)
    else:
        # the lane is how the hit sounds: what came new into the spectrum at that instant, from low
        # (a kick, left) to bright (a hi-hat, right), measured against the hits around it, so every
        # part of the song uses all the lanes
        offs = np.arange(-w, w + 1)
        win = np.clip(idx[cand][:, None] + offs[None, :], 3, n - 3)
        peak = win[np.arange(len(cand)), env[win].argmax(axis=1)]
        new = np.clip(np.maximum(bands[peak + 1], bands[peak + 2]).astype(np.float32) - bands[peak - 3], 0, None) + 1e-3
        cen = (new * np.arange(bands.shape[1])).sum(axis=1) / new.sum(axis=1)
        cen -= 2.5 * (kinds[0][cand] > np.maximum(0.6, kinds[1][cand]))      # a clear kick is low, whatever rang with it
        # a note of the tune goes by its pitch instead: higher is further right, among the notes of
        # the tune around it (an octave jump of the note finder is folded back)
        tn = tuned[cand]
        pc = pitch[cand].copy()
        recent: deque = deque(maxlen=6)
        for j in np.flatnonzero(tn):
            if recent:
                mid = float(np.median(recent))
                while pc[j] - mid > 9:
                    pc[j] -= 12
                while pc[j] - mid < -9:
                    pc[j] += 12
            recent.append(pc[j])
        pitch[cand] = pc
        lane_c = np.zeros(len(cand), int)
        cuts = (0.34, 0.56, 0.78) if nl == 4 else tuple(np.linspace(0, 1, nl + 1)[1:-1] + 0.06)
        cuts_t = tuple(np.linspace(0, 1, nl + 1)[1:-1])
        for kind, val, reach in ((False, cen, 12.0), (True, pc, 6.0)):
            js = np.flatnonzero(tn == kind)
            tk, vk = tc[js], val[js]
            lo = np.searchsorted(tk, tk - reach)
            hi = np.searchsorted(tk, tk + reach)
            for m, j in enumerate(js):
                near_c = vk[lo[m]:hi[m]]
                rank = (float((near_c < vk[m]).sum()) + 0.5 * float((near_c == vk[m]).sum())) / max(1, len(near_c))
                lane_c[j] = int(np.searchsorted(cuts_t if kind else cuts, rank))
        # a riff that comes back is played the same way: bars with the same rhythm in the same
        # kind of part of the song get the same lanes as the first time (the tune goes by its notes)
        memo: dict = {}
        for b in np.unique(bar):
            js = np.flatnonzero(bar == b)
            if tn[js].any():
                continue
            mk = (bgroup[b], tuple(q[cand[js]]), int(parity[b]))
            if mk in memo:
                lane_c[js] = memo[mk]
            else:
                memo[mk] = lane_c[js].copy()
        # the tune's direction always shows: the same note again is the same pad, a higher one is
        # never further left, a lower one never further right
        prev = -1
        for j in np.flatnonzero(tn):
            if prev >= 0 and tc[j] - tc[prev] < 2.5 * beat:
                if pc[j] == pc[prev]:
                    lane_c[j] = lane_c[prev]
                elif pc[j] > pc[prev]:
                    lane_c[j] = min(nl - 1, max(lane_c[j], lane_c[prev] + (1 if lane_c[prev] < nl - 1 else 0)))
                else:
                    lane_c[j] = max(0, min(lane_c[j], lane_c[prev] - (1 if lane_c[prev] > 0 else 0)))
            prev = j
        span = min(nl, cfg["span"])
        if span < nl and len(cand):
            # few pads at a time: for a bar or two the hand stays on pads next to each other (low hits
            # left, bright ones right), and from there it moves one pad over at most
            # where on the pads: how low or bright this stretch is next to the ones around it, so a song
            # visits all the pads
            grp = bar // cfg["bars"]
            gs = np.unique(grp)
            sel = [np.flatnonzero(grp == g) for g in gs]
            mean = np.array([float(cen[js].mean()) for js in sel])
            base = -1
            for qi, js in enumerate(sel):
                around = mean[max(0, qi - 8): qi + 9]
                rank = (float((around < mean[qi]).sum()) + 0.5 * float((around == mean[qi]).sum()) - 0.5) / max(1, len(around) - 1)
                b = int(np.clip(math.floor(rank * (nl - span + 1)), 0, nl - span))
                base = b if base < 0 else int(np.clip(b, base - 1, base + 1))
                mid = float(np.median(lane_c[js]))
                lane_c[js] = np.clip(base + (span - 1) // 2 + np.sign(lane_c[js] - mid) * np.ceil(np.abs(lane_c[js] - mid)),
                                     base, base + span - 1).astype(int)
        if echo:
            off = sub[cand] != 0
            for j in range(1, len(cand)):
                if off[j] and not tn[j] and tc[j] - tc[j - 1] < 0.6 * beat:
                    lane_c[j] = lane_c[j - 1]
                elif tc[j] - tc[j - 1] < 1.1 * beat:
                    lane_c[j] = int(np.clip(lane_c[j], lane_c[j - 1] - 1, lane_c[j - 1] + 1))
    lane = np.zeros(len(grid), int)
    lane[cand] = lane_c
    chord_thr = float(np.percentile(score[cand], 100.0 * (1.0 - cfg["chords"]))) if len(cand) and cfg["chords"] else 9e9
    ts, ls = [], []
    last = [-9.0] * nl
    last_any = -9.0
    for i in cand:
        t = float(grid[i])
        picks = [int(lane[i])]
        if score[i] > chord_thr:                    # one of the song's big hits: two pads at once
            picks.append((picks[0] + nl // 2) % nl)
        if t - last_any < cfg["step"] and t - last_any > 1e-6:
            continue
        for ln in picks:
            if t - last[ln] < cfg["gap"]:
                if kit:
                    continue
                # the same pad again too soon: move to the lane next to it if that one is free
                alt = ln + (1 if ln < nl // 2 else -1)
                if t - last[alt] < cfg["gap"] or alt in picks:
                    continue
                ln = alt
            ts.append(t)
            ls.append(ln)
            last[ln] = t
            last_any = t
    ts, ls = np.array(ts), np.array(ls, int)
    dur = np.zeros(len(ts))
    if len(ts) and cfg["holds"] > 0:
        # long notes: where what was struck keeps ringing (the bands that came up with the hit stay up)
        p = np.clip(np.round((ts - song.pos0) * HOP_RATE).astype(int), 3, n - 4)
        came = np.clip(bands[p + 2].astype(np.float32) - bands[p - 3], 0, None)
        top = np.argsort(came, axis=1)[:, -4:]
        rings = np.zeros(len(ts))
        span = int(min(4.5 * beat, 6.0) * HOP_RATE)
        for j in range(len(ts)):
            seg = bands[p[j] + 2: p[j] + 2 + span][:, top[j]].astype(np.float32).mean(axis=1)
            if len(seg) < 10 or seg[0] < 60:
                continue
            seg = np.convolve(seg, np.ones(8) / 8.0, mode="same")
            gone = np.flatnonzero(seg < 0.86 * seg[0])
            rings[j] = (gone[0] if len(gone) else len(seg)) / HOP_RATE
        if has_tune:                                   # a note of the tune lasts as long as the tune stays on it
            sl = np.clip(np.searchsorted(grid, ts - 1e-6), 0, len(grid) - 1)
            for j in np.flatnonzero(tuned[sl]):
                same = (song.tone[p[j] + 2: p[j] + 2 + span].astype(int) - int(pitch[sl[j]])) % 12 == 0
                gone = np.flatnonzero(np.convolve(~same, np.ones(6), mode="valid") >= 6)   # away for 60 ms
                rings[j] = max(rings[j], (gone[0] if len(gone) else len(same)) / HOP_RATE)
        chord = np.zeros(len(ts), bool)
        same = np.flatnonzero(np.diff(ts) < 1e-6)
        chord[same], chord[same + 1] = True, True
        order = [j for j in np.argsort(-rings) if rings[j] >= 0.95 * beat and not chord[j]]
        keep = np.ones(len(ts), bool)
        budget = int(cfg["holds"] * len(ts))
        taken: list = []
        for j in order:
            if budget <= 0:
                break
            if not keep[j]:
                continue
            t0, ln = ts[j], ls[j]
            nxt = np.flatnonzero((ls == ln) & (ts > t0) & keep)
            room = (ts[nxt[0]] - t0 - max(cfg["gap"], 0.5 * beat)) if len(nxt) else 9.0
            d = math.floor(min(rings[j], room, cfg["hold_max"] * beat) / (beat / 2.0)) * beat / 2.0
            if d < beat * 0.99:
                continue
            if any(a < t0 + d + 0.5 * beat and t0 < b + 0.5 * beat for a, b in taken):
                continue                               # one long note at a time
            if cfg["alone"] != "none":
                inside_h = (ts > t0 + 1e-6) & (ts < t0 + d + 0.25 * beat) & keep
                if cfg["alone"] == "near":
                    inside_h &= np.abs(ls - ln) == 1
                keep &= ~inside_h
            dur[j] = d
            taken.append((t0, t0 + d))
            budget -= 1
        ts, ls, dur = ts[keep], ls[keep], dur[keep]
    big = np.zeros(len(ts), bool)
    for d in np.asarray(song.drops, np.float64):
        # the drop: every pad at once (the two outer ones on Easy), and room around it
        if not len(ts) or not (ts[0] + beat < d < ts[-1] - beat):
            continue
        td = float(beats[int(np.argmin(np.abs(beats - d)))])
        keep = ~((ts > td - 0.75 * beat) & (ts < td + 0.75 * beat))
        over = (dur > 0) & (ts < td) & (ts + dur > td - beat)
        cut = np.floor((td - beat - ts[over]) / (beat / 2.0)) * beat / 2.0
        dur[over] = np.where(cut >= beat * 0.99, cut, 0.0)
        lanes_d = [0, nl - 1] if diff == "easy" else list(range(nl))
        ts = np.concatenate([ts[keep], np.full(len(lanes_d), td)])
        ls = np.concatenate([ls[keep], lanes_d])
        dur = np.concatenate([dur[keep], np.zeros(len(lanes_d))])
        big = np.concatenate([big[keep], np.ones(len(lanes_d), bool)])
        o = np.lexsort((ls, ts))
        ts, ls, dur, big = ts[o], ls[o], dur[o], big[o]
    sl = np.clip(np.searchsorted(grid, ts - 1e-6), 0, len(grid) - 1)
    note_pitch = np.where(tuned[sl] & ~big, pitch[sl], 0.0) if len(ts) else np.zeros(0)
    # what the hit was, for its sound: kick, snare, hi-hat or something else; a note of the tune whose pitch
    # isn't known is pitch -1
    if len(ts):
        kind = ls if kit else np.where(drums[:, sl].max(axis=0) > 0.15, drums[:, sl].argmax(axis=0), 3)
        note_pitch = np.where((note_pitch <= 0) & (kinds[:, sl].argmax(axis=0) == 3) & ~big & (not kit), -1.0, note_pitch)
    else:
        kind = np.zeros(0, int)
    # a note for every lane, for the hits that have none of their own: the notes the song uses most
    scale = song_scale(song.tone[:n], song.tclr[:n]) if song.tone is not None and song.tclr is not None else None
    return Chart(key, title, diff, ts, ls, song.downbeats, song.end, dur, big, pitch=note_pitch, kind=kind, scale=scale,
                 led=float(led.mean()), **extra)


class Scores:
    """The best result per song, mode and difficulty (scores.json next to the learned songs)."""

    def __init__(self, path: str | None = None):
        self.path = path or scores_file()
        self.data: dict = {}
        try:
            with open(self.path, encoding="utf-8") as fh:
                d = json.load(fh)
            if isinstance(d, dict):
                self.data = d
        except Exception:
            pass

    def entry(self, key: str, mode: str, diff: str) -> dict:
        e = self.data.get(f"{key}|{mode}|{diff}")
        return e if isinstance(e, dict) else {}

    def best(self, key: str, mode: str, diff: str) -> int:
        try:
            return int(self.entry(key, mode, diff).get("score", 0))
        except Exception:
            return 0

    def put(self, key: str, mode: str, diff: str, res: dict) -> bool:
        if res["score"] <= self.best(key, mode, diff):
            return False
        self.data[f"{key}|{mode}|{diff}"] = dict(score=res["score"], acc=round(res["acc"], 4), combo=res["max_combo"],
                                                 grade=res["grade"], title=res["title"])
        data = json.dumps(self.data, indent=1)

        def work():
            try:
                os.makedirs(os.path.dirname(self.path), exist_ok=True)
                with open(self.path + ".tmp", "w", encoding="utf-8") as fh:
                    fh.write(data)
                os.replace(self.path + ".tmp", self.path)
            except Exception:
                pass
        threading.Thread(target=work, daemon=True).start()
        return True


class Player:
    """One player's round: their own copy of the notes, their score and what the picture shows of it."""

    def __init__(self, idx: int = 0):
        self.idx = idx
        self.chart: Chart | None = None
        self.lane_hit = [(-1e9, 0)] * MAX_LANES     # (engine time, judgement) of each lane's last hit
        self.lane_press = [-1e9] * MAX_LANES        # engine time of each lane's last pad press
        self.judge = (-1e9, 0, 0, 0.0)              # (engine time, judgement, lane, how far off in s)
        self.flash = np.zeros(MAX_LANES, np.float32)
        self.reset()

    def reset(self):
        self.score = self.combo = self.max_combo = 0
        self.counts = {PERFECT: 0, GOOD: 0, OK: 0, MISSED: 0}
        self.holding = [-1] * MAX_LANES             # the long note each lane is holding
        self.hold_pts = 0.0
        self.holds_done = self.holds_all = 0
        self.next_miss = 0
        self.meter = 0.0                            # show time: how full
        self.show = 0.0                             # show time: seconds left (0 = not running)
        self.shows = 0
        self.auto_next = 0                          # autoplay: the next note it hits
        self.auto_up = [-1.0] * MAX_LANES           # autoplay: song time each lane's pad comes up (-1: it is up)

    def multiplier(self) -> int:
        return (1 + min(3, self.combo // 10)) * (2 if self.show > 0 else 1)

    @property
    def ready(self) -> bool:
        return self.show <= 0 and self.meter >= METER_READY


class Game:
    def __init__(self, engine=None, settings: dict | None = None, scores: Scores | None = None):
        self.e = engine
        self.s = settings if settings is not None else (engine.s if engine is not None else {})
        self.scores = scores or Scores()
        self.on = False
        self.diff = self.s.get("game_diff", "normal") if self.s.get("game_diff") in DIFFS else "normal"
        self.mode = self.s.get("game_mode", "pads") if self.s.get("game_mode") in MODES else "pads"
        self.part = self.s.get("game_part", "auto") if self.s.get("game_part") in PARTS else "auto"
        self.players = [Player(0)]
        self.status = "idle"          # idle, waiting (no song), unknown (song not learned), playing, paused
        self.result: dict | None = None
        self.result_t = -1e9
        self.dirty = False            # settings changed (the UI saves them)
        self._inbox: deque = deque(maxlen=256)
        self._song = None
        self._scale_t = 0.0           # when the notes heard so far were last looked at for the song's key
        self._scale_open = False      # the song's key may still change with what is heard
        self._key = None              # the key the lanes play in (0..11 major, 12..23 minor), while it may change
        self._charts: dict = {}
        self.gt = 0.0                 # the game's song clock (seconds into the song)
        self.g_now = 0.0              # the engine time it belongs to
        self.running = False          # the song clock runs
        self._errs: deque = deque(maxlen=16)
        # the lights: a drop that was hit, a miss, how hot the playing is
        self.blind = 0.0
        self.dip = 0.0
        self.heat = 0.0
        # timing check: tap along with the beat
        self.calib: dict | None = None
        self.note = ("", -1e9)        # a short message for the picture (text, engine time)
        # practice: one part of the song, over and over
        self.loop: tuple | None = None
        self.seek_to: float | None = None      # the engine asks the player to jump here
        self._seek_t = -1e9
        # sound: what the pads play, and the music player's volume that dips on a miss
        self.sound = None
        self._sound_lock = threading.Lock()
        self._genre = None
        self.duck = 0.0               # how far the music is turned down right now (0..1)
        self.volume = None            # game_sound.PlayerVolume, made when it is first needed
        if not self.s.get("game_sound"):
            self.s["game_sound"] = "click" if self.s.get("game_click") else "auto"
        threading.Thread(target=self._recover_volume, daemon=True).start()

    # ---------------------------------------------------------------- on / off
    @property
    def chart(self) -> Chart | None:
        return self.players[0].chart

    def start(self, diff: str | None = None, mode: str | None = None):
        if diff in DIFFS:
            self.diff = diff
            self.s["game_diff"] = diff
        if mode in MODES:
            self.mode = mode
            self.s["game_mode"] = mode
        self.dirty = True
        self.players = [Player(i) for i in range(MODES[self.mode]["players"])]
        self._song, self.result, self.calib, self.loop = None, None, None, None
        self.status = "waiting"
        self.on = True
        self.duck = 0.0
        if self.s.get("game_sound", "auto") != "off":      # the sound device takes a moment to open: not on the first hit
            threading.Thread(target=self._get_sound, daemon=True).start()

    def stop(self):
        self.on = False
        self.status = "idle"
        self.duck = 0.0
        if self.volume is not None:
            self.volume.restore()
        self._song, self.calib, self.loop = None, None, None
        for p in self.players:
            p.chart = None

    def set_diff(self, diff: str):
        if diff in DIFFS and diff != self.diff:
            self.diff = diff
            self.s["game_diff"] = diff
            self.dirty = True
            if self.on:
                self._finish()
                self._song = None          # a fresh chart from where the song is now

    def set_part(self, part: str):
        if part in PARTS and part != self.part:
            self.part = part
            self.s["game_part"] = part
            self.dirty = True
            if self.on:
                self._finish()
                self._song = None          # a fresh chart from where the song is now

    def playing(self) -> str:
        """What the player is playing in this song: "Guitar", "Drums", "Keys and drums"."""
        c = self.chart
        if c is None:
            return ""
        if c.mode == "kit" or c.led < 0.2:
            return "Drums"
        from .game_sound import INSTRUMENTS, MELODIC, instrument_for
        s = self.s.get("game_sound", "auto")
        name = INSTRUMENTS[s if s in MELODIC else instrument_for(self._genre)]
        return name if c.led > 0.8 else f"{name} and drums"

    def set_mode(self, mode: str):
        if mode in MODES and mode != self.mode:
            if self.on:
                self._finish()
                self.start(mode=mode)
            else:
                self.mode = mode
                self.s["game_mode"] = mode
                self.dirty = True

    @property
    def autoplay(self) -> bool:
        """RAVE plays the notes itself, every one on time: a demo of the song (no best score)."""
        return bool(self.s.get("game_autoplay", False))

    @property
    def takes_pads(self) -> bool:
        return self.on

    @property
    def offset(self) -> float:
        """Seconds the player hears the song later than the song clock says."""
        return float(self.s.get("game_offset_ms", 0.0)) / 1000.0

    def say(self, text: str):
        self.note = (text, self.g_now)

    # ---------------------------------------------------------------- input
    def press(self, lane: int, vel: float = 1.0, stamp: float | None = None, player: int = 0):
        """A pad went down. stamp: time.perf_counter() of the moment itself."""
        if self.on and 0 <= lane < MAX_LANES:
            self._inbox.append((player, int(lane), True, float(vel), stamp))
            if self.s.get("game_sound", "auto") != "off":
                self._play(player, int(lane), float(vel), stamp)

    def release(self, lane: int, stamp: float | None = None, player: int = 0):
        """The pad came up again (it matters for long notes)."""
        if self.on and 0 <= lane < MAX_LANES:
            self._inbox.append((player, int(lane), False, 0.0, stamp))
            if self.sound is not None:
                self.sound.release((player, int(lane)))

    def fire(self, player: int = 0):
        """Show time, if the meter is full enough."""
        if self.on:
            self._inbox.append((player, -1, True, 1.0, None))

    # ---------------------------------------------------------------- sound
    @staticmethod
    def _recover_volume():
        try:
            from .game_sound import PlayerVolume
            PlayerVolume.recover()
        except Exception:
            pass

    def _get_sound(self):
        with self._sound_lock:
            if self.sound is None:
                try:
                    from .game_sound import GameSound
                    self.sound = GameSound(float(self.s.get("game_sound_vol", 60)) / 100.0)
                except Exception:
                    self.s["game_sound"] = "off"           # no sound device: don't try on every hit
                    self.dirty = True
                    return None
                self.sync_surge()
            return self.sound

    def sync_surge(self):
        """Surge XT plays the notes when it is switched on and installed, the built-in synth when not."""
        snd = self.sound
        if snd is None:
            return
        try:
            from .surge import missing
            on = bool(self.s.get("game_surge", True)) and not missing()
            was = snd.surge
            snd.use_surge(on, self.s.get("game_surge_patches") or {})
            c = self.chart
            if snd.surge is not None and snd.surge is not was and c is not None and self.on:
                self._prepare_sound(c)
        except Exception:
            pass

    def set_surge_patch(self, name: str, path: str | None):
        """Another Surge XT patch for one sound (None: Surge XT's own default)."""
        chosen = dict(self.s.get("game_surge_patches") or {})
        if path:
            chosen[name] = path
        else:
            chosen.pop(name, None)
        self.s["game_surge_patches"] = chosen
        self.dirty = True
        snd = self.sound
        if snd is not None and snd.surge is not None:
            snd.surge.set_patch(name, path)
            if self.chart is not None and self.on:
                self._prepare_sound(self.chart)

    def _peek(self, p: Player, lane: int, stamp: float | None) -> int:
        """The note this press is going to hit (-1: none). Like _judge, but right away, on the
        thread the press came in on: the sound can't wait for the next frame."""
        c = p.chart
        if c is None or lane >= c.lanes:
            return -1
        t = self.gt + ((stamp - self.g_now) if stamp is not None else 0.0) - self.offset
        ids = c.by_lane[lane]
        k = int(np.searchsorted(c.t[ids], t)) if len(ids) else 0
        best, err = -1, WIN_MAX
        for j in (k - 2, k - 1, k, k + 1):
            if 0 <= j < len(ids) and c.state[ids[j]] == PENDING and abs(c.t[ids[j]] - t) <= err:
                best, err = int(ids[j]), abs(float(c.t[ids[j]] - t))
        return best

    def voice(self, c: Chart, i: int, lane: int) -> tuple:
        """What a hit on note i sounds like: ("drum", kind), ("click", lane) or (instrument, MIDI note)."""
        from .game_sound import MELODIC, instrument_for
        s = self.s.get("game_sound", "auto")
        if s == "click":
            return "click", lane
        kind, pit = int(c.kind[i]), float(c.pitch[i])
        # Auto: the tune on the instrument that fits the song, everything else as the drum it was. A note of
        # the tune without a known pitch gets its lane's note only if those notes are the song's own
        if s == "drums" or (s == "auto" and (c.mode == "kit" or pit == 0 or (pit < 0 and not c.own_scale))):
            return "drum", kind
        inst = s if s in MELODIC else instrument_for(self._genre)
        return inst, (pit if pit > 0 else float(c.scale[lane % len(c.scale)]))

    def _play(self, player: int, lane: int, vel: float, stamp: float | None):
        snd = self.sound or self._get_sound()
        if snd is None or player >= len(self.players):
            return
        try:
            snd.volume = float(self.s.get("game_sound_vol", 60)) / 100.0
            p = self.players[player]
            c = p.chart
            n = max(1, (c.lanes if c is not None else MODES[self.mode]["lanes"]) - 1)
            pan = (lane / n - 0.5) * 1.2 if len(self.players) == 1 else (-0.7 if player == 0 else 0.7)
            if self.calib is not None or c is None or not self.running:
                snd.click(lane, pan)
                return
            if p.holding[lane] >= 0:
                return
            i = self._peek(p, lane, stamp)
            if i < 0:
                snd.dead(pan)
                return
            what, x = self.voice(c, i, lane)
            if what == "click":
                snd.click(lane, pan)
            elif what == "drum":
                snd.drum(x, vel, pan)
                if c.big[i]:
                    snd.drum(0, vel, pan)
            else:
                snd.note(what, x, float(c.dur[i]), vel, pan, key=(player, lane))
        except Exception:
            pass

    def _prepare_sound(self, c: Chart):
        """The notes of this chart, ready before they are played."""
        snd = self.sound
        if snd is None or self.s.get("game_sound", "auto") in ("off", "click", "drums"):
            return
        from .game_sound import fit
        notes = set()
        for i in range(len(c.t)):
            what, x = self.voice(c, i, int(c.lane[i]))
            if what not in ("drum", "click"):
                notes.add((what, fit(x, what), float(c.dur[i])))
        snd.prepare(notes)

    def _let_go(self, p: Player, lane: int, t: float):
        """A long note ends: the pad came up, or the note is over. t: song time."""
        i = p.holding[lane]
        c = p.chart
        p.holding[lane] = -1
        if i < 0 or c is None or i >= len(c.t):
            return
        end = c.t[i] + c.dur[i]
        if t >= end - HOLD_SLACK:
            c.hold[i], c.held[i] = HELD, end
            p.score += HOLD_BONUS * p.multiplier()
            p.holds_done += 1
            p.meter = min(1.0, p.meter + METER_HOLD) if p.show <= 0 else p.meter
            p.lane_hit[lane] = (self.g_now, PERFECT)
            p.flash[lane] = 1.0
        else:
            c.hold[i], c.held[i] = DROPPED, max(c.t[i], t)
            self.duck = min(1.0, self.duck + 0.25)
            if self.sound is not None:
                self.sound.release((p.idx, lane))

    def _fire(self, p: Player):
        if p.ready:
            p.show = SHOW_SECONDS * p.meter
            p.shows += 1
            p.flash[:] = 1.0
            self.blind = max(self.blind, 0.7)

    def _tap(self, stamp: float | None):
        """Timing check: a tap, measured against the song's nearest beat."""
        c, cal = self.chart, self.calib
        if c is None or cal is None or len(c.beats) < 4 or not self.running:
            return
        t = self.gt + ((stamp - self.g_now) if stamp is not None else 0.0)
        j = int(np.argmin(np.abs(c.beats - t)))
        cal["taps"].append(float(t - c.beats[j]))
        if len(cal["taps"]) < CALIB_TAPS:
            return
        errs = np.array(cal["taps"][4:])                  # the first taps are finding the beat
        beat = float(np.median(np.diff(c.beats)))
        # taps wrap around the beat: measure them around their own middle
        mid = float(np.angle(np.exp(2j * np.pi * errs / beat).mean())) / (2 * np.pi) * beat
        errs = (errs - mid + beat / 2) % beat - beat / 2 + mid
        spread = float(np.percentile(errs, 75) - np.percentile(errs, 25))
        if spread > 0.09:
            cal["taps"] = []
            self.say("Too uneven to tell. Once more: tap every beat")
            return
        ms = float(np.clip(np.median(errs) * 1000.0, -300.0, 300.0))
        self.s["game_offset_ms"] = round(ms, 1)
        self.dirty = True
        self.calib = None
        self._errs.clear()
        self.say(f"Timing set: {ms:+.0f} ms")
        self._skip_to(self.gt)

    def _judge(self, p: Player, lane: int, vel: float, stamp: float | None):
        now = self.g_now
        p.lane_press[lane] = now
        c = p.chart
        if self.calib is not None:
            self._tap(stamp)
            return
        if c is None or not self.running or lane >= c.lanes or p.holding[lane] >= 0:
            return
        t = self.gt + ((stamp - now) if stamp is not None else 0.0) - self.offset
        ids = c.by_lane[lane]
        if not len(ids):
            return
        k = int(np.searchsorted(c.t[ids], t))
        best, err = -1, 9.0
        for j in (k - 2, k - 1, k, k + 1):
            if 0 <= j < len(ids) and c.state[ids[j]] == PENDING and abs(c.t[ids[j]] - t) < abs(err):
                best, err = int(ids[j]), float(t - c.t[ids[j]])
        if best < 0 or abs(err) > WIN_MAX:
            if self.diff == "hard" and p.combo:      # Hard only: a pad with no note under it breaks the run
                p.combo = 0
                p.judge = (now, MISSED, lane, 0.0)
            return
        for st, (win, _name, pts, _w) in zip((PERFECT, GOOD, OK), WINDOWS):
            if abs(err) <= win:
                break
        c.state[best] = st
        self.duck *= 0.3                             # a hit: the music comes back
        p.combo += 1
        p.max_combo = max(p.max_combo, p.combo)
        p.score += pts * p.multiplier()
        p.counts[st] += 1
        p.lane_hit[lane] = (now, st)
        p.judge = (now, st, lane, err)
        if p.show <= 0:
            p.meter = min(1.0, p.meter + METER[st])
            if len(self.players) > 1 and p.meter >= 1.0:
                self._fire(p)                        # two players have no pad to spare: it fires by itself when full
        if c.dur[best] > 0:                          # a long note: keep the pad down
            c.hold[best], c.held[best] = HOLDING, c.t[best]
            p.holding[lane] = best
            p.holds_all += 1
        # a harder hit is a bigger flash
        p.flash[lane] = (1.0 if st == PERFECT else (0.75 if st == GOOD else 0.5)) * (0.55 + 0.45 * min(1.0, vel))
        if c.big[best]:                              # the drop, hit: the blinders go
            p.flash[:] = 1.0
            self.blind = 1.0
        # early or late every time? Then it is the sound's delay, not the player: follow it slowly
        self._errs.append(err)
        if len(self._errs) == self._errs.maxlen and self.s.get("game_auto_offset", False):
            med = float(np.median(self._errs))
            if abs(med) > 0.012:
                new = min(300.0, max(-300.0, float(self.s.get("game_offset_ms", 0.0)) + med * 1000.0 * 0.4))
                self.s["game_offset_ms"] = round(new, 1)
                self.dirty = True
            self._errs.clear()

    # ---------------------------------------------------------------- timing check, practice
    def calibrate(self, on: bool = True):
        """Tap any pad on the beat, 16 times: the middle of the taps is the sound's delay."""
        if on and self.on:
            self.calib = dict(taps=[])
        elif not on and self.calib is not None:
            self.calib = None
            self._skip_to(self.gt)

    def practice(self, on: bool = True) -> bool:
        """Loop the part of the song that is playing (it needs a player that lets RAVE jump: Spotify does)."""
        c = self.chart
        if not on or c is None or not self.running:
            self.loop = None
            return False
        t = self.gt
        a, b = max(0.0, t - 8.0), min(c.end - 1.0, t + 16.0)
        for sa, sb, _r in c.sections:
            if sa <= t < sb:
                a, b = sa, sb
                break
        if b - a < 10.0:                                # a very short part: take what follows with it
            b = min(c.end - 1.0, a + 16.0)
        self.loop = (float(a), float(b))
        return True

    # ---------------------------------------------------------------- every frame
    def _load(self, song, key: str):
        ck = (id(song), self.diff, self.mode, self.part)
        if ck not in self._charts:
            self._charts.clear()
            self._charts[ck] = build_chart(song, self.diff, self.mode, self.part)
        for p in self.players:
            p.chart = self._charts[ck].fresh()
            p.reset()
        self._song = song
        self._genre = getattr(song, "genre", None)
        self.loop = None
        self._scale_t = 0.0
        tone, tclr = getattr(song, "tone", None), getattr(song, "tclr", None)
        self._scale_open = tclr is None or np.count_nonzero((tclr > 0) & (tone > 0)) < SCALE_SURE
        self._key = None
        if self._scale_open and tclr is not None:
            fits = key_fits(tone, tclr)
            self._key = None if fits is None else int(np.argmax(fits))     # the key the stored notes gave
        self._prepare_sound(self._charts[ck])

    def _find_scale(self, now: float):
        """A song that isn't known well enough yet to be sure of its key: while it plays, song learning
        catches its leading notes, and every few seconds the lanes' notes follow the key heard so far
        (another key only when it fits clearly better, so the notes don't go back and forth)."""
        c = self.chart
        if c is None or not self._scale_open or now - self._scale_t < 3.0:
            return
        self._scale_t = now
        lr = getattr(self.e, "learner", None)
        tc = getattr(lr, "tones", None)
        if tc is None or getattr(lr, "song", None) is not self._song:
            return
        fits = key_fits(tc.tone, tc.tclr)
        if fits is None:
            return
        best = int(np.argmax(fits))
        if self._key is not None and fits[best] < fits[self._key] + KEY_SWITCH:
            return                                     # not clearly better: the notes stay (no back and forth)
        self._key = best
        sc = key_scale(best)
        if c.own_scale and list(c.scale) == sc:
            return
        for ch in [self._charts.get((id(self._song), self.diff, self.mode, self.part))] + [p.chart for p in self.players]:
            if ch is not None:
                ch.scale, ch.own_scale = list(sc), True
        self._prepare_sound(c)

    def _skip_to(self, t: float):
        """Start (or land after a seek) at song time t: what is behind doesn't count, what comes does."""
        for p in self.players:
            c = p.chart
            if c is None:
                continue
            ahead = c.t >= t + 1.0
            c.state[ahead] = PENDING
            c.hold[ahead] = NO_HOLD
            c.hold[c.hold == HOLDING] = DROPPED
            c.state[~ahead & (c.state == PENDING)] = SKIPPED
            p.holding = [-1] * MAX_LANES
            p.next_miss = int(np.searchsorted(c.t, t))

    def _autoplay(self, now: float):
        """Hit every note when it reaches the line, as a player would: the pad goes down on time (its time
        stamp is the note's own moment, between two frames), comes up again 0.1 s later or at the end of a
        long note, and show time fires as soon as it can."""
        t = self.gt - self.offset
        for p in self.players:
            c = p.chart
            if c is None:
                continue
            for lane in range(MAX_LANES):
                up = p.auto_up[lane]
                if 0.0 <= up <= t:
                    p.auto_up[lane] = -1.0
                    self.release(lane, stamp=now - (t - up), player=p.idx)
            if p.auto_next > 0 and p.auto_next <= len(c.t) and c.t[p.auto_next - 1] > t + 0.05:
                p.auto_next = int(np.searchsorted(c.t, t))             # the song went back
            i = p.auto_next
            while i < len(c.t) and c.t[i] <= t:
                if c.state[i] == PENDING and t - c.t[i] < WIN_MAX:
                    lane = int(c.lane[i])
                    if p.auto_up[lane] >= 0.0:                         # (still down: up first)
                        p.auto_up[lane] = -1.0
                        self.release(lane, stamp=now - (t - c.t[i]) - 0.001, player=p.idx)
                    self.press(lane, 0.85, now - (t - float(c.t[i])), p.idx)
                    p.auto_up[lane] = float(c.t[i]) + (float(c.dur[i]) if c.dur[i] > 0 else 0.1)
                i += 1
            p.auto_next = i
            if p.ready and len(self.players) == 1:
                self.fire(p.idx)

    def _result(self, p: Player) -> dict | None:
        c = p.chart
        judged = sum(p.counts.values())
        if c is None or judged < 12:
            return None
        worth = sum(p.counts[st] * w for st, (_, _, _, w) in zip((PERFECT, GOOD, OK), WINDOWS))
        acc = worth / judged
        return dict(title=c.title, diff=c.diff, mode=c.mode, score=int(p.score), acc=acc, max_combo=int(p.max_combo),
                    counts=dict(p.counts), notes=judged, whole=judged / max(1, len(c.t)) >= 0.8,
                    holds=(p.holds_done, p.holds_all), grade=next(g for a, g in GRADES if acc >= a), player=p.idx)

    def _finish(self):
        res = [r for r in (self._result(p) for p in self.players) if r is not None]
        key = self.chart.key if self.chart is not None else ""
        if res:
            out = dict(players=res, mode=self.mode, practice=self.loop is not None or self.autoplay, winner=None)
            if len(self.players) > 1 and len(res) > 1 and res[0]["score"] != res[1]["score"]:
                out["winner"] = max(res, key=lambda r: r["score"])["player"]
            for r in res:
                r["old_best"] = self.scores.best(key, r["mode"], r["diff"])
                r["best"] = bool(len(self.players) == 1 and r["whole"] and not out["practice"]
                                 and self.scores.put(key, r["mode"], r["diff"], r))
            self.result, self.result_t = out, self.g_now
        for p in self.players:
            p.chart = None
            p.reset()
        self.loop = None

    def tick(self, now: float, dt: float, song_key: str, song, song_t: float | None):
        """song: the LearnedSong that is playing (None: not learned), song_t: seconds into it, when known."""
        if not self.on:
            self._inbox.clear()
            self.blind = self.dip = self.heat = self.duck = 0.0
            return
        self.g_now = now
        self.duck *= math.exp(-dt / 1.6)
        self.blind *= math.exp(-dt / 0.3)
        self.dip *= math.exp(-dt / 0.25)
        for p in self.players:
            p.flash *= math.exp(-dt / 0.22)
        if song is None or song_t is None:
            if self.chart is not None and song is not self._song:
                self._finish()
            self.running = False
            self.status = ("unknown" if song_key and song is None else "waiting") if self.chart is None else "paused"
        else:
            if song is not self._song or self.chart is None:
                self._finish()
                self._load(song, song_key)
                self.gt = song_t
                self._skip_to(song_t)
            pred = self.gt + (dt if self.running else 0.0)
            err = song_t - pred
            if abs(err) > 0.35:                       # a seek (or the clock found its place)
                self.gt = song_t
                self._skip_to(song_t)
            else:
                self.gt = pred + err * 0.08
            self.running = True
            self.status = "playing"
            self._find_scale(now)
            if self.autoplay and self.calib is None:
                self._autoplay(now)
        while self._inbox:
            pi, lane, down, vel, stamp = self._inbox.popleft()
            if pi >= len(self.players):
                continue
            p = self.players[pi]
            if lane < 0:
                self._fire(p)
            elif down:
                self._judge(p, lane, vel, stamp)
            elif p.holding[lane] >= 0:
                self._let_go(p, lane, self.gt + ((stamp - now) if stamp is not None else 0.0) - self.offset)
        self._set_volume()
        if self.chart is None or not self.running:
            return
        if self.calib is not None:                    # the timing check: the notes wait
            return
        t = self.gt - self.offset
        heat = 0.0
        for p in self.players:
            c = p.chart
            for lane, i in enumerate(p.holding):      # long notes pay while the pad stays down
                if i < 0:
                    continue
                if t >= c.t[i] + c.dur[i]:
                    self._let_go(p, lane, t)
                    continue
                c.held[i] = max(c.held[i], t)
                p.hold_pts += dt * HOLD_RATE * p.multiplier()
                p.flash[lane] = max(p.flash[lane], 0.55)
            if p.hold_pts >= 1.0:
                p.score += int(p.hold_pts)
                p.hold_pts -= int(p.hold_pts)
            if p.show > 0:                            # show time runs out, and the meter with it
                p.show = max(0.0, p.show - dt)
                p.meter = p.show / SHOW_SECONDS
            i = p.next_miss
            while i < len(c.t) and c.t[i] < t - WIN_MAX:
                if c.state[i] == PENDING:
                    c.state[i] = MISSED
                    p.holds_all += int(c.dur[i] > 0)
                    p.counts[MISSED] += 1
                    self.duck = min(1.0, self.duck + 0.5)       # the music drops away; two in a row and it is nearly gone
                    if p.combo >= 5:
                        p.judge = (now, MISSED, int(c.lane[i]), 0.0)
                        self.dip = 1.0
                    p.combo = 0
                i += 1
            p.next_miss = i
            heat = max(heat, 1.0 if p.show > 0 else min(1.0, p.combo / 40.0))
        self.heat += (heat - self.heat) * min(1.0, dt * 2.0)
        c = self.chart
        if self.loop is not None:                     # practice: back to the start of the part
            a, b = self.loop
            if self.gt > b and now - self._seek_t > 4.0:
                self.seek_to, self._seek_t = max(0.0, a - 2.5), now
            elif self.gt > b + 6.0:                   # the player didn't jump
                self.loop = None
                self.say("This player doesn't let RAVE jump back")
        if self.gt > min(c.end - 0.3, (c.t[-1] + 2.5) if len(c.t) else 0.0):
            end = c.end
            self._finish()
            self._song = song                          # this song is done: no second round until the next one
            for p in self.players:
                p.chart = Chart(c.key, c.title, c.diff, [], [], [], end, lanes=c.lanes, mode=c.mode)

    def _set_volume(self):
        """A missed note turns the music player down, a hit brings it back (one player only: two
        would turn each other's music down)."""
        on = (self.s.get("game_duck", True) and len(self.players) == 1 and self.running and self.calib is None
              and self.chart is not None)
        level = 1.0 - 0.7 * self.duck if on else 1.0
        if not on:
            self.duck = 0.0
        if self.volume is None:
            if level > 0.995:
                return
            from .game_sound import PlayerVolume
            self.volume = PlayerVolume()
        app = getattr(getattr(self.e, "nowplaying", None), "app", "") if self.e is not None else ""
        self.volume.set(app or "", level)

    # ---------------------------------------------------------------- the strip
    def render(self, img: np.ndarray, lut: np.ndarray) -> np.ndarray:
        """Add the hits to the strip's frame (0..1). lut: the show's palette (256 colours, 0..1).
        One player's lanes span the strip; two players have a half each."""
        if not self.on:
            return img
        n = len(img)
        out = None
        x = (np.arange(n) + 0.5) / n
        np_ = len(self.players)
        for p in self.players:
            if float(p.flash.max()) < 0.02 or p.chart is None:
                continue
            out = img.copy() if out is None else out
            nl = p.chart.lanes
            cols = lut[lane_lut(nl)]
            boost = 1.5 if p.show > 0 else 1.0        # show time: every hit is wider and whiter
            xp = (x - p.idx / np_) * np_ * nl         # this player's part of the strip, in lanes
            for ln in range(nl):
                lv = float(p.flash[ln])
                if lv < 0.02:
                    continue
                shape = np.clip(1.0 - np.abs(xp - (ln + 0.5)) / ((0.5 + 0.5 * lv) * boost), 0.0, 1.0) ** 1.5
                out += (shape * lv * lv * boost)[:, None] * (0.6 * cols[ln] + 0.4)
        if self.blind > 0.02:
            out = img.copy() if out is None else out
            out += self.blind * self.blind
        return img if out is None else np.clip(out, 0.0, 1.0)

    # ---------------------------------------------------------------- the picture
    def time_at(self, now: float) -> float:
        """Song time at engine time `now` (the picture is drawn between engine frames)."""
        return self.gt + (min(0.1, max(0.0, now - self.g_now)) if self.running else 0.0) - self.offset
