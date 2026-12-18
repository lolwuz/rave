"""Pad game: play a learned song on the controller.

A learned song knows where its kicks, snares, hi-hats and other hits are. The game turns them
into notes in lanes that fall towards a line; hit the lane's pad when the note is on the line,
keep it down for a note with a tail. The visualizer draws it over the selected look
(game_view.py); the strip flashes in the lane's colour on every hit.

Modes: pads (four lanes, a lane is how the hit sounds), along (play the lead and improvise),
kit (kick / snare / hi-hat / crash),
keys (five lanes on the keyboard: C D E F G) and duel (two players, bank A against bank B).

The lead and drum parts use recorded attacks, including pickups and syncopation.
pad_chart.py chooses the playable melody and drum_notes follows the kit. The
beat grid ranks accents and supplies visual guides and calibration taps.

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

from .drums import HAT, bar_places, drum_candidates, nearest_onsets
from .learn import HOP_RATE
from .pad_chart import pad_notes
from .play_along import PadMap, Riff, melody
from .hooks import play_hooks
from .performance import BASS_SCALE, director_part, guided_part

GUIDED = ("along", "bass", "vocal", "harmony")
DETAILED = ("bass", "vocal", "harmony", "director", "band")

MAX_LANES = 5
MODES = {
    "pads": dict(name="Pads", lanes=4, players=1, labels=("1", "2", "3", "4")),
    "along": dict(name="Play Along", lanes=4, players=1, labels=("D", "F", "J", "K")),
    "bass": dict(name="Bass", lanes=4, players=1, labels=("D", "F", "J", "K")),
    "harmony": dict(name="Harmony", lanes=4, players=1, labels=("D", "F", "J", "K")),
    "vocal": dict(name="Vocals", lanes=4, players=1, labels=("D", "F", "J", "K")),
    "director": dict(name="Director", lanes=4, players=1, labels=("D", "F", "J", "K")),
    "band": dict(name="Band", lanes=4, players=2, labels=("1", "2", "3", "4")),
    "kit": dict(name="Drum kit", lanes=4, players=1, labels=("KICK", "SNARE", "HI-HAT", "CRASH")),
    "keys": dict(name="Keys", lanes=5, players=1, labels=("C", "D", "E", "F", "G")),
    "duel": dict(name="Two players", lanes=4, players=2, labels=("1", "2", "3", "4")),
}
MODE_KEYS = list(MODES)
KEY_LANES = {0: 0, 2: 1, 4: 2, 5: 3, 7: 4}       # keys mode: the note in its octave -> lane (C D E F G of any octave)
# Density per second, minimum gaps (same lane / any lane), travel time,
# share of simultaneous accents, maximum hold in beats and melodic hand span.
DIFFS = {
    "beginner": dict(name="Beginner", rate=1.35, gap=.48, step=.48, lead=2.65, chords=0., hold_max=2., span=2),
    "easy": dict(name="Easy", rate=2.3, gap=.30, step=.30, lead=2.3, chords=0., hold_max=2., span=2),
    "normal": dict(name="Normal", rate=3.2, gap=.20, step=.15, lead=2., chords=.03, hold_max=2., span=4),
    "hard": dict(name="Hard", rate=3.4, gap=.13, step=.085, lead=1.6, chords=.16, hold_max=4., span=5),
    "expert": dict(name="Expert", rate=5.1, gap=.105, step=.075, lead=1.45, chords=.16, hold_max=4., span=5),
}
DIFF_KEYS = ["beginner", "easy", "normal", "hard", "expert"]
# the drums, played as the drummer plays them (drum_notes): notes a second at most in a bar; how much a hit
# on the beat, on the half beat and anywhere else counts; how many of the kicks and snares get the hi-hat
# or cymbal that was struck with them as a second pad
DRUMS = {
    "easy": dict(rate=2.1, grid=(1.7, 0.9, 0.45), hats=0.0),
    "normal": dict(rate=3.4, grid=(1.25, 1.1, 0.85), hats=0.0),
    "hard": dict(rate=5.2, grid=(1.1, 1.0, 0.95), hats=0.2),
}
DRUMS["beginner"] = dict(rate=1.3, grid=(2., .45, .2), hats=0.)
DRUMS["expert"] = dict(rate=6., grid=(1., 1., 1.), hats=.30)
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
FREE_NOTES = (57, 60, 62, 64, 67)    # A minor pentatonic until the song gives us a key
LISTEN, TOGETHER, LEAD, FREESTYLE = range(1, 5)   # 0 is an ordinary note outside a lesson


def lane_lut(n: int) -> np.ndarray:
    """Where on the show's palette each of n lanes takes its colour."""
    return np.linspace(24, 216, n).astype(int)


def scores_file() -> str:
    return os.path.join(os.environ.get("APPDATA", os.path.expanduser("~")), "WLEDAudio", "scores.json")


class Chart:
    """A song's notes at one difficulty: times (seconds into the song), lanes and what became of them."""

    def __init__(self, key: str, title: str, diff: str, t, lane, bars, end: float, dur=None, big=None,
                 lanes: int = 4, mode: str = "pads", beats=None, sections=None, pitch=None, kind=None, scale=None,
                 led: float = 0.0, pad_map: PadMap | None = None):
        self.key, self.title, self.diff, self.mode = key, title, diff, mode
        self.lanes = lanes
        self.t = np.asarray(t, np.float64)
        self.lane = np.asarray(lane, np.int8)
        self.dur = np.zeros(len(self.t)) if dur is None else np.asarray(dur, np.float64)   # > 0: a long note, hold the pad
        self.big = np.zeros(len(self.t), bool) if big is None else np.asarray(big, bool)   # the drop: every pad at once
        self.pitch = np.zeros(len(self.t)) if pitch is None else np.asarray(pitch, np.float64)   # the tune's notes (MIDI), 0 = a hit
        self.kind = np.full(len(self.t), 3, np.int8) if kind is None else np.asarray(kind, np.int8)   # kick, snare, hi-hat, other
        self.own_scale = scale is not None                   # the lanes' notes are the song's own
        self.scale = list(scale if scale is not None else FREE_NOTES)
        self.led = float(led)                                # how much of the song the tune leads
        self.pad_map = pad_map
        # Preserve intervals across the entire Play Along chart. A low
        # synth hook can already be in the bass instrument's register.
        self.bass_shift = 0 if mode == "bass" else -24
        if mode == "along" and len(self.pitch):
            low = self.pitch.min()
            self.bass_shift = 0 if low < 40 else -12 if low < 52 else -24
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
        if mode in GUIDED:
            # Each playthrough starts fresh. The cached pad map is immutable.
            self.riffs = pad_map.riffs if pad_map and len(self.t) else ()
            self.riff_times = self.t[[r.first for r in self.riffs]]
            self.riff_first = np.zeros(len(self.t), bool)
            self.riff_last = np.zeros(len(self.t), bool)
            self.riff_number = {}
            for r in self.riffs:
                self.riff_first[r.first] = self.riff_last[r.stop - 1] = True
                self.riff_number[r.stop - 1] = r.number
            self.visits: dict[int, int] = {}
            self.stage = np.zeros(len(self.t), np.uint8)
            self.optional = np.zeros(len(self.t), bool)
            self.teaching = False

    def plan_lessons(self, first: int, enabled: bool):
        """Preview what each return will teach. Only visits actually heard count
        when planning again after a seek or a practice loop."""
        self.teaching = enabled
        self.stage.fill(0)
        if enabled:
            visits = self.visits.copy()
            for riff in self.riffs:
                if riff.first < first:
                    continue
                stage = min(FREESTYLE, visits.get(riff.number, 0) + 1)
                self.stage[riff.first:riff.stop] = stage
                visits[riff.number] = stage
        # A toggle can arrive in the late-hit window of an already demonstrated
        # note. Keep that note exempt from misses when the guide switches off.
        future = self.stage[first:]
        self.optional[first:] = (future == LISTEN) | ((future == FREESTYLE) & ~self.riff_last[first:])

    def fresh(self, key: str = "") -> "Chart":
        """The same notes, not played yet (every player gets their own)."""
        return Chart(key or self.key, self.title, self.diff, self.t, self.lane, self.bars, self.end, self.dur, self.big,
                     self.lanes, self.mode, self.beats, self.sections, self.pitch, self.kind,
                     self.scale if self.own_scale else None, self.led, self.pad_map)

    def _join_riffs(self, detailed: "Chart", n: int, start: int) -> tuple[Riff, ...]:
        """Riff numbers are local to a chart. Match returning phrases by
        their intervals and relative timing, as in play_along._riffs."""
        kept = [r for r in self.riffs if r.stop <= n]
        known = {}
        for r in self.riffs:
            if r.stop <= n or r.number in self.visits:
                steps = tuple(np.diff(self.pitch[r.first:r.stop]))
                known.setdefault(steps, {})[r.number] = self.t[r.first:r.stop] - self.t[r.first]
        next_number = max(set(self.visits) | {r.number for r in kept}, default=0) + 1
        numbers = {}
        for r in detailed.riffs:
            if r.first < start:
                continue  # never start a lesson halfway through a phrase
            if r.number not in numbers:
                steps = tuple(np.diff(detailed.pitch[r.first:r.stop]))
                times = detailed.t[r.first:r.stop] - detailed.t[r.first]
                for number, ref in known.get(steps, {}).items():
                    ratio = times[-1] / ref[-1]
                    if .75 <= ratio <= 1.25 and np.all(abs(times - ref * ratio) <= .08):
                        numbers[r.number] = number
                        break
                else:
                    numbers[r.number] = next_number
                    next_number += 1
            kept.append(Riff(n + r.first - start, n + r.stop - start, numbers[r.number]))
        return tuple(kept)

    def _join_pad_map(self, detailed: "Chart", n: int, start: int, now: float) -> PadMap:
        """Keep the current hand position until the next incoming phrase."""
        old, new = self.pad_map, detailed.pad_map
        riffs = self._join_riffs(detailed, n, start)
        if not n:
            return PadMap(new.changes, new.notes, riffs, new.gates)
        last = max(now, self.t[n-1])
        left = np.searchsorted(old.changes, last, side="right")
        changes, notes = old.changes[:left], old.notes[:left+1]
        if start < len(detailed.t):
            first = detailed.t[start]
            right = np.searchsorted(new.changes, first, side="right")
            if notes[-1] != new.notes[right]:
                switch = max(first - .45, (last + first) * .5, min(first - .08, self.t[n-1] + old.gates[n-1]))
                changes += (switch,)
                notes += (new.notes[right],)
            changes += new.changes[right:]
            notes += new.notes[right+1:]
        return PadMap(changes, notes, riffs, old.gates[:n] + new.gates[start:])

    def update_ahead(self, detailed: "Chart", now: float) -> "Chart":
        """Upgrade a running pad chart without moving notes already on screen.
        The retained indices include active holds and the player's score history.
        """
        boundary = now + self.lead
        n = self.t.searchsorted(boundary)
        if self.mode == "along":
            if detailed.pad_map is None:
                return self
            if n:
                # Finish the entire displayed lesson, including its last sustain.
                n = next((r.stop for r in self.riffs if r.first < n < r.stop), n)
                gap = max(self.pad_map.gates[n-1], DIFFS[self.diff]["step"])
                boundary = max(boundary, self.t[n-1] + gap - 1e-6)
            else:
                boundary = -math.inf   # Include a newly found pickup after a rewind.
        elif n:
            boundary = max(boundary, self.t[n-1] + self.dur[n-1] + DIFFS[self.diff]["gap"])
        start = detailed.t.searchsorted(boundary)
        fields = {name: np.concatenate((getattr(self, name)[:n], getattr(detailed, name)[start:]))
                  for name in ("t", "lane", "dur", "pitch", "kind", "big")}
        updated = Chart(self.key, self.title, self.diff, bars=self.bars, end=self.end, lanes=self.lanes,
                        mode=self.mode, beats=self.beats, sections=self.sections, led=detailed.led,
                        scale=self.scale if self.own_scale else None,
                        pad_map=self._join_pad_map(detailed, n, start, now) if self.mode == "along" else None, **fields)
        updated.state[:n], updated.hold[:n], updated.held[:n] = self.state[:n], self.hold[:n], self.held[:n]
        if self.mode == "along":
            # Plan beyond the retained lessons as if they finish. Only the
            # actual performances count when the player seeks or loops.
            updated.visits = self.visits.copy()
            for r in updated.riffs:
                if r.stop <= n and self.stage[r.first]:
                    updated.visits[r.number] = max(updated.visits.get(r.number, 0), int(self.stage[r.first]))
            updated.plan_lessons(n, self.teaching)
            updated.visits = self.visits.copy()
            updated.stage[:n], updated.optional[:n] = self.stage[:n], self.optional[:n]
        return updated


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


def drum_notes(song, diff: str, nl: int):
    """Choose playable drum attacks. Grid position affects priority only:
    a pickup, swung eighth or dragging backbeat keeps its recorded time."""
    cfg, dc = DIFFS[diff], DRUMS[diff]
    t, kind, st, reg = drum_candidates(song)
    if not len(t):
        return t, kind.copy(), kind

    bar, place, group, _, seconds = bar_places(song, t)
    room = np.maximum(1, np.floor(dc["rate"] * seconds + .5).astype(int))
    cell = (group * 32 + place) * 4 + kind
    mean = np.bincount(cell, weights=st) / np.maximum(1, np.bincount(cell))
    worth = (.75 * st + .25 * mean[cell]) * (.8 + .4 * reg)
    worth *= np.array([1., 1., .48, .85])[kind]
    if len(song.beats) >= 2:
        sub = np.where(place % 4 == 0, 0, np.where(place % 2 == 0, 1, 2))
        worth *= np.array(dc["grid"])[sub]

    # A kick and a cymbal often peak a hop or two apart. Keep the main
    # attack, then consider the cymbal for a second pad at that instant.
    main = np.flatnonzero(kind < HAT)
    cymbal = np.flatnonzero(kind >= HAT)
    pair = np.full(len(t), -1)
    if len(main) and len(cymbal):
        closest = main[nearest_onsets(t[main], t[cymbal])]
        together = abs(t[closest] - t[cymbal]) <= .03
        pair[cymbal[together]] = closest[together]

    lane = np.minimum(kind, nl - 1)
    used = np.zeros(len(t), bool)
    gap, step = cfg["gap"] - 1e-6, cfg["step"] - 1e-6
    lo = np.searchsorted(t, t - gap, side="right")
    hi = np.searchsorted(t, t + gap)
    order = np.argsort(-worth, kind="stable")
    for j in order:
        if room[bar[j]] <= 0 or pair[j] >= 0:
            continue
        around = np.flatnonzero(used[lo[j]:hi[j]]) + lo[j]
        if len(around) and (np.min(abs(t[around] - t[j])) < step or (lane[around] == lane[j]).any()):
            continue
        used[j] = True
        room[bar[j]] -= 1

    # Only add a second pad for a detected cymbal. A section change or
    # lighting accent by itself gives no evidence that one was struck.
    extra = np.full(len(t), -1)
    if cfg["chords"] > 0 and nl >= 4:
        hats = int(dc["hats"] * used.sum())
        for i in order[pair[order] >= 0]:
            j = pair[i]
            if not used[j] or extra[j] >= 0 or room[bar[j]] <= 0 or (kind[i] == HAT and not hats):
                continue
            near = slice(lo[j], hi[j])
            if (used[near] & (lane[near] == kind[i])).any() or (extra[near] == kind[i]).any():
                continue
            extra[j] = kind[i]
            hats -= int(kind[i] == HAT)
            room[bar[j]] -= 1
    add = extra >= 0
    ts, ls, ks = np.r_[t[used], t[add]], np.r_[lane[used], extra[add]], np.r_[kind[used], extra[add]]
    o = np.lexsort((ls, ts))
    return ts[o], ls[o], ks[o]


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
    line = getattr(song, "timeline", None)
    if mode in DETAILED and line:
        extra["sections"] = line.sections
    if mode == "director":
        if not line:
            return Chart(key, title, diff, [], [], [], song.end, **extra)
        rows, extra["sections"] = director_part(song, diff, drum_notes(song, diff, nl),
                                                 melody(song, diff, FREE_NOTES))
        t, lane, dur, pitch, kind = zip(*rows) if rows else ([],)*5
        return Chart(key, title, diff, t, lane, song.downbeats, song.end, dur,
                     pitch=pitch, kind=kind, led=1., **extra)
    if mode in GUIDED or mode == "band":
        tone, clarity = getattr(song, "tone", None), getattr(song, "tclr", None)
        scale = song_scale(tone, clarity) if tone is not None and clarity is not None else None
        if mode in ("bass", "band"):
            scale = BASS_SCALE
        part_mode = "bass" if mode == "band" else mode
        t, lane, dur, pitch, pads = (play_hooks(song, diff, scale or FREE_NOTES) if mode == "along" else
                                     guided_part(song, diff, part_mode, scale or FREE_NOTES))
        return Chart(key, title, diff, t, lane, song.downbeats, song.end, dur, pitch=pitch,
                     scale=scale, led=1., pad_map=pads, **extra)
    drum_only = kit or (mode != "keys" and part == "drums")
    auto = mode != "keys" and part == "auto" and not kit
    drums = drum_notes(song, diff, nl) if drum_only or auto else None
    if drum_only:
        ts, ls, kind = drums
        dur, pitch = np.zeros(len(ts)), np.zeros(len(ts))
    else:
        rows = pad_notes(song, diff, cfg, nl, drums, getattr(song, "genre", None) in BEAT_STYLES)
        ts, ls, dur, pitch, kind = map(np.asarray, zip(*rows) if rows else ([],)*5)

    # A drop lights up a real attack. Only Auto has the all-pad flourish.
    # A drop marker in a rest must never create a playable note.
    big = np.zeros(len(ts), bool)
    for drop in song.drops:
        if not len(ts):
            break
        j = int(np.argmin(np.abs(ts - drop)))
        if abs(ts[j] - drop) > .10:
            continue
        at = ts[j]
        if auto and np.any(np.abs(drums[0] - at) <= .045):
            near = np.abs(ts - at) < max(.25, cfg["gap"])
            over = (ts < at) & (ts + dur > at - cfg["gap"])
            dur[over] = 0.
            lanes = [0, nl-1] if diff in ("easy", "beginner") else list(range(nl))
            keep = ~near
            ts = np.r_[ts[keep], np.full(len(lanes), at)]
            ls = np.r_[ls[keep], lanes]
            kind = np.r_[kind[keep], lanes]
            dur = np.r_[dur[keep], np.zeros(len(lanes))]
            pitch = np.r_[pitch[keep], np.zeros(len(lanes))]
            big = np.r_[big[keep], np.ones(len(lanes), bool)]
            order = np.lexsort((ls, ts))
            ts, ls, kind, dur, pitch, big = (v[order] for v in (ts, ls, kind, dur, pitch, big))
        else:
            big[ts == at] = True
    tone, clarity = getattr(song, "tone", None), getattr(song, "tclr", None)
    scale = song_scale(tone, clarity) if tone is not None and clarity is not None else None
    led = float(np.mean(pitch != 0)) if len(ts) else 0.
    return Chart(key, title, diff, ts, ls, song.downbeats, song.end, dur, big, pitch=pitch, kind=kind,
                 scale=scale, led=led, **extra)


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
        self.guide_next = 0
        self.guide_until = [-1.] * MAX_LANES        # the guide has its own voices, independent of the pads
        self.team = 1
        self.practice_run = False

    def multiplier(self) -> int:
        return self.team * (1 + min(3, self.combo // 10)) * (2 if self.show > 0 else 1)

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
        self._song = self._timeline = self._hook_track = None
        self._scale_t = 0.0           # when the notes heard so far were last looked at for the song's key
        self._scale_open = False      # the song's key may still change with what is heard
        self._key = None              # the key the lanes play in (0..11 major, 12..23 minor), while it may change
        self._charts: dict = {}
        self._ended = False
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
        self._inbox.clear()
        self.players = [Player(i) for i in range(MODES[self.mode]["players"])]
        self._song, self.result, self.calib, self.loop = None, None, None, None
        self._ended = False
        self.status = "waiting"
        self.on = True
        self.running = False
        self.duck = 0.0
        if self.s.get("game_sound", "auto") != "off":      # the sound device takes a moment to open: not on the first hit
            threading.Thread(target=self._start_sound, daemon=True).start()

    def stop(self):
        self.on = False
        self._release_pads()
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
        if self.mode in DETAILED:
            if self.mode == "director" and self.chart:
                return self.part_at(self.gt)
            return MODES[self.mode]["name"]
        if self.mode in GUIDED:
            from .game_sound import INSTRUMENTS
            return INSTRUMENTS[self._instrument()]
        c = self.chart
        if c is None:
            return ""
        if c.mode == "kit" or c.led < 0.2:
            return "Drums"
        from .game_sound import INSTRUMENTS, MELODIC, instrument_for
        s = self.s.get("game_sound", "auto")
        name = INSTRUMENTS[s if s in MELODIC else instrument_for(self._genre)]
        return name if c.led > 0.8 else f"{name} and drums"

    def part_status(self):
        if self.mode not in DETAILED:
            drums = self.mode == "kit" or (self.mode != "keys" and self.part == "drums")
            return "No clear drum hits in this recording." if drums else "No clear notes in this recording."
        if self._timeline is None:
            return "Waiting for detailed Song Data. Check the analysis for this song."
        return f"No clear {MODES[self.mode]['name'].lower()} part in this recording."

    def part_at(self, t):
        if self.chart:
            for a, b, name in self.chart.sections:
                if a <= t < b:
                    return name
        return "Director"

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
    def score_mode(self) -> str:
        """Teaching has fewer scored notes. Keep the two sets of best scores separate."""
        return self.mode + "_teach" if self.mode in ("along", "bass", "vocal") and self.s.get("game_teach", True) else self.mode

    @property
    def teaching(self) -> bool:
        return self.score_mode.endswith("_teach") and not self.autoplay

    def lesson(self, t: float):
        """Current riff or a short advance cue, in the same time as the falling notes."""
        c = self.chart
        if not (self.teaching and self.running and self.calib is None and c is not None
                and c.mode in GUIDED and c.riffs):
            return None
        i = int(c.riff_times.searchsorted(t, side="right"))
        if i:
            r = c.riffs[i - 1]
            last = r.stop - 1
            if (c.stage[r.first] and t <= c.t[last] + max(.32, c.dur[last])
                    and (r.stop == len(c.t) or t < c.t[r.stop])):
                return r, int(c.stage[r.first]), False
        if i < len(c.riffs) and c.riff_times[i] - t <= min(c.lead, 1.4):
            r = c.riffs[i]
            if c.stage[r.first]:
                return r, int(c.stage[r.first]), True
        return None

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
        if self.on and 0 <= lane < MODES[self.mode]["lanes"]:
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
    def _start_sound(self):
        if self._get_sound() is not None and self.on and self.mode in GUIDED:
            self._prepare_sound(self.chart)

    def _release_pads(self):
        self._stop_guide()
        if self.sound is not None:
            for p in self.players:
                for lane in range(MODES[self.mode]["lanes"]):
                    self.sound.release((p.idx, lane))

    def _stop_guide(self, t: float = math.inf):
        """Only release the teacher's notes. The player can hold the same pad."""
        p = self.players[0]
        for lane, end in enumerate(p.guide_until):
            if 0. <= end <= t:
                p.guide_until[lane] = -1.
                if self.sound is not None:
                    self.sound.release(("guide", lane))

    def _instrument(self) -> str:
        """Play Along keeps a melodic voice even if the last game used drums or clicks."""
        from .game_sound import MELODIC, instrument_for
        if self.mode == "bass":
            return "bass"
        sound = self.s.get("game_sound", "auto")
        if self.mode == "harmony" and sound not in MELODIC:
            return "keys"
        return sound if sound in MELODIC else instrument_for(self._genre if self.chart is not None else None)

    def pad_notes(self, t: float | None = None) -> tuple:
        """Sounding pitches of Play Along's four pads, also between targets and before sync."""
        c = self.chart
        if c is not None and c.pad_map is not None:
            notes = c.pad_map.at(self.gt - self.offset if t is None else t)
        else:
            notes = (c.scale if c is not None else BASS_SCALE if self.mode == "bass" else FREE_NOTES)[:4]
        # Move the whole line for bass. Folding individual notes into the
        # instrument's range would turn an upward step into a downward leap.
        shift = c.bass_shift if c is not None else (0 if self.mode == "bass" else -24)
        if self._instrument() != "bass":
            shift = 0
        return tuple(m + shift for m in notes)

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
            if snd.surge is not None and snd.surge is not was and self.on and (c is not None or self.mode in GUIDED):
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
            if self.on and (self.chart is not None or self.mode in GUIDED):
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
            if 0 <= j < len(ids) and c.state[ids[j]] == PENDING:
                ix = int(ids[j])
                delta = float(t-c.t[ix])
                # Two fast notes on one pad can share most of their hit
                # window. Don't steal a good late tap for the next hold.
                if (c.mode in DETAILED and 0 <= delta <= WINDOWS[1][0] and j+1 < len(ids)
                        and c.t[ids[j+1]]-t >= .025):
                    return ix
                if abs(delta) < err or (best < 0 and abs(delta) == err):
                    best, err = ix, abs(delta)
        return best

    def voice(self, c: Chart, i: int, lane: int) -> tuple:
        """What a hit on note i sounds like: ("drum", kind), ("click", lane) or (instrument, MIDI note)."""
        from .game_sound import MELODIC, instrument_for
        if c.mode == "band" and c.pitch[i] == 0:
            return "drum", int(c.kind[i])
        if c.mode in ("bass", "band") and c.pitch[i] > 0:
            return "bass", int(c.pitch[i])
        if c.mode == "director":
            part = self.part_at(c.t[i])
            if part == "Drums":
                return "drum", int(c.kind[i])
            return ("bass" if part == "Bass" else self._instrument()), int(c.pitch[i])
        if c.mode in GUIDED:
            inst = self._instrument()
            return inst, int(c.pitch[i]) + (c.bass_shift if inst == "bass" else 0)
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
            if self.mode in GUIDED and self.calib is None:
                # The player's key-up controls the release, even on an unscored fill.
                # Near a hand change, honour an early/late hit on its intended note.
                i = self._peek(p, lane, stamp) if self.running and c is not None else -1
                if i >= 0:
                    inst, pitch = self.voice(c, i, lane)
                    length = max(2, math.ceil(c.dur[i]))
                else:
                    t = self.gt - self.offset
                    if self.running and stamp is not None:
                        t += stamp - self.g_now
                    inst, pitch, length = self._instrument(), self.pad_notes(t)[lane], 2
                snd.note(inst, pitch, length, vel, pan, key=(player, lane), exact=True)
                return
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
            else:
                snd.note(what, x, float(c.dur[i]), vel, pan, key=(player, lane), exact=c.mode in ("band", "director"))
        except Exception:
            pass

    def _prepare_sound(self, c: Chart | None):
        """The notes of this chart, ready before they are played."""
        snd = self.sound
        if snd is None or self.s.get("game_sound", "auto") == "off":
            return
        if self.mode in GUIDED:
            inst = self._instrument()
            notes = {(inst, m, 2) for m in self.pad_notes()}
            if c is not None and c.pad_map is not None:
                shift = c.bass_shift if inst == "bass" else 0
                notes.update((inst, m + shift, 2) for pads in c.pad_map.notes for m in pads)
                notes.update((inst, int(m) + shift, math.ceil(d)) for m, d in zip(c.pitch, c.dur) if d > 2)
            snd.prepare(notes)
            return
        if c is None or self.s.get("game_sound") in ("click", "drums"):
            return
        from .game_sound import fit
        notes = set()
        for i in range(len(c.t)):
            what, x = self.voice(c, i, int(c.lane[i]))
            if what not in ("drum", "click"):
                notes.add((what, x if c.mode in ("band", "director") else fit(x, what), float(c.dur[i])))
        snd.prepare(notes)

    def _let_go(self, p: Player, lane: int, t: float):
        """A long note ends: the pad came up, or the note is over. t: song time."""
        i = p.holding[lane]
        c = p.chart
        p.holding[lane] = -1
        if i < 0 or c is None or i >= len(c.t):
            return
        end = c.t[i] + c.dur[i]
        slack = min(HOLD_SLACK, .25 * c.dur[i]) if c.mode in GUIDED else HOLD_SLACK
        if t >= end - slack:
            c.hold[i], c.held[i] = HELD, end
            p.score += HOLD_BONUS * p.multiplier()
            p.holds_done += 1
            p.meter = min(1.0, p.meter + METER_HOLD) if p.show <= 0 else p.meter
            p.lane_hit[lane] = (self.g_now, PERFECT)
            p.flash[lane] = 1.0
        else:
            c.hold[i], c.held[i] = DROPPED, max(c.t[i], t)
            if c.mode not in GUIDED:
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

    def _team_bonus(self):
        bonus = 2 if all(p.combo >= 10 for p in self.players) else 1
        for p in self.players:
            p.team = bonus

    def _judge(self, p: Player, lane: int, vel: float, stamp: float | None):
        now = self.g_now
        p.lane_press[lane] = now
        c = p.chart
        if self.calib is not None:
            self._tap(stamp)
            return
        if self.mode in GUIDED:
            p.flash[lane] = max(p.flash[lane], .4 + .45 * min(1., vel))
        if c is None or not self.running or lane >= c.lanes or p.holding[lane] >= 0:
            return
        t = self.gt + ((stamp - now) if stamp is not None else 0.0) - self.offset
        if not len(c.by_lane[lane]):
            return
        best = self._peek(p, lane, stamp)
        if best < 0:
            if self.diff in ("hard", "expert") and p.combo and c.mode not in GUIDED:
                p.combo = 0
                p.judge = (now, MISSED, lane, 0.0)
            return
        err = float(t-c.t[best])
        if c.mode in GUIDED and c.optional[best]:
            return                                # play freely without taking the demonstration's place
        for st, (win, _name, pts, _w) in zip((PERFECT, GOOD, OK), WINDOWS):
            if abs(err) <= win:
                break
        c.state[best] = st
        self.duck *= 0.3                             # a hit: the music comes back
        p.combo += 1
        p.max_combo = max(p.max_combo, p.combo)
        if self.mode == "band":
            self._team_bonus()
            partner = self.players[1-p.idx]
            if any(0 <= now-hit < .075 for hit, _ in partner.lane_hit):
                self.blind = max(self.blind, .24)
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
            self._stop_guide()
            self.calib = dict(taps=[])
        elif not on and self.calib is not None:
            self.calib = None
            self._skip_to(self.gt)

    def practice_target(self, target):
        c = self.chart
        if not self.running or c is None or not len(c.t):
            return False
        if target == "riff":
            riffs = getattr(c, "riffs", ())
            if not riffs:
                return False
            riff = min(riffs, key=lambda r: abs(c.t[r.first] - self.gt))
            a, b = c.t[riff.first], c.t[riff.stop-1] + c.dur[riff.stop-1] + .55
        elif target == "chorus":
            choices = [(a,b) for a,b,section in c.sections if section == "chorus"]
            if not choices:
                return False
            a,b = min(choices, key=lambda ab: abs(ab[0]-self.gt))
        elif target in ("missed", "hardest"):
            times = c.t[c.state == MISSED] if target == "missed" else c.t
            if not len(times):
                return False
            # Find the densest eight seconds of notes or actual misses.
            spans = times.searchsorted(times+8.) - np.arange(len(times))
            a = times[int(spans.argmax())]
            b = a + 8.5
        else:
            return False
        self.loop = (float(a), min(c.end-.12, max(float(a)+2., float(b))))
        self.seek_to, self._seek_t = max(0., float(a)-2.5), self.g_now
        for player in self.players:
            player.practice_run = True
        return True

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
        for player in self.players:
            player.practice_run = True
        return True

    # ---------------------------------------------------------------- every frame
    def _chart_sources(self, song):
        # Whole-song learning can publish several lead tracks independently
        # of the full analysis. Only Play Along consumes those early notes.
        hook = getattr(song, "hook_track", None) if self.mode == "along" else None
        return getattr(song, "timeline", None), hook

    def _chart_for(self, song):
        line, hook = self._chart_sources(song)
        if self._timeline is not line or self._hook_track is not hook:
            self._charts.clear()
        self._timeline, self._hook_track = line, hook
        ck = (id(song), self.diff, self.mode, self.part)
        if ck not in self._charts:
            self._charts.clear()
            self._charts[ck] = build_chart(song, self.diff, self.mode, self.part)
        return self._charts[ck]

    def _load(self, song, key: str):
        chart = self._chart_for(song)
        for p in self.players:
            if self.mode == "band" and p.idx:
                drums = drum_notes(song, self.diff, 4) if self._timeline else ([], [], [])
                p.chart = Chart(song.meta["key"], chart.title, self.diff, drums[0], drums[1],
                                song.downbeats, song.end, kind=drums[2], mode="band", sections=song.sections)
            else:
                p.chart = chart.fresh()
            p.reset()
        self._song = song
        self._ended = False
        self._genre = getattr(song, "genre", None)
        self.loop = None
        self._scale_t = 0.0
        tone, tclr = getattr(song, "tone", None), getattr(song, "tclr", None)
        self._scale_open = tclr is None or np.count_nonzero((tclr > 0) & (tone > 0)) < SCALE_SURE
        self._key = None
        if self._scale_open and tclr is not None:
            fits = key_fits(tone, tclr)
            self._key = None if fits is None else int(np.argmax(fits))     # the key the stored notes gave
        if self.mode in DETAILED:
            self._scale_open = False
        self._prepare_sound(chart)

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
        self._release_pads()
        audible = t - self.offset
        for p in self.players:
            c = p.chart
            if c is None:
                continue
            # Keep the pickup for a guided start or demo. A human joining
            # mid-song needs a second to react, autoplay can start immediately.
            opening = (c.mode in GUIDED or self.autoplay) and audible <= .1
            first = 0 if opening else int(c.t.searchsorted(audible - .01))
            ahead = c.t >= audible + 1.
            if opening or self.autoplay:
                ahead[first:] = True
            if c.mode in GUIDED:
                c.plan_lessons(first, self.teaching)
                p.guide_next = first
                # Demonstrations don't require a one-second reaction window.
                ahead |= c.stage == LISTEN
            c.state[ahead] = PENDING
            c.hold[ahead] = NO_HOLD
            c.hold[c.hold == HOLDING] = DROPPED
            c.state[~ahead & (c.state == PENDING)] = SKIPPED
            p.holding = [-1] * MAX_LANES
            p.next_miss = p.auto_next = first
            p.auto_up = [-1.] * MAX_LANES

    def _teach(self, now: float, p: Player, c: Chart, t: float):
        """Sound the first two passes on a separate voice. No synthetic pad
        presses, timing samples, points or miss penalties for a demonstration."""
        self._stop_guide(t)
        i = p.guide_next
        while i < len(c.t) and c.t[i] <= t:
            stage = c.stage[i]
            if stage and c.riff_last[i]:
                c.visits[c.riff_number[i]] = int(stage)
            if stage in (LISTEN, TOGETHER) and t - c.t[i] < WIN_MAX:
                lane = int(c.lane[i])
                gate = c.pad_map.gates[i]
                p.guide_until[lane] = max(t + .04, c.t[i] + gate)
                if stage == LISTEN:
                    p.lane_press[lane] = now
                    p.flash[lane] = .9
                self._guide_note(c, i, lane, .85 if stage == LISTEN else .30)
            i += 1
        p.guide_next = i
        if i and c.stage[i - 1] == LISTEN:
            lane = int(c.lane[i - 1])
            if p.guide_until[lane] > t:
                p.flash[lane] = max(.55, p.flash[lane])     # keep the strip lit through a held note

    def _guide_note(self, c: Chart, i: int, lane: int, gain: float):
        snd = self.sound
        if snd is None or self.s.get("game_sound", "auto") == "off":
            return
        try:
            inst, pitch = self.voice(c, i, lane)
            snd.volume = float(self.s.get("game_sound_vol", 60)) / 100.
            snd.note(inst, pitch, max(2, math.ceil(c.dur[i])), pan=(lane / 3 - .5) * 1.2,
                     key=("guide", lane), exact=True, gain=gain)
        except Exception:
            # A failed patch or audio device must not interrupt the show.
            self.say("Guide sound unavailable")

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
        if c is None:
            return None
        required = len(c.t) - (int(c.optional.sum()) if c.mode in GUIDED else 0)
        minimum = min(12, required) if c.mode in GUIDED and c.riffs else 12
        if not judged or judged < minimum:
            return None
        worth = sum(p.counts[st] * w for st, (_, _, _, w) in zip((PERFECT, GOOD, OK), WINDOWS))
        acc = worth / judged
        return dict(title=c.title, diff=c.diff, mode=c.mode, score=int(p.score), acc=acc, max_combo=int(p.max_combo),
                    counts=dict(p.counts), notes=judged, whole=judged / max(1, required) >= 0.8,
                    holds=(p.holds_done, p.holds_all), grade=next(g for a, g in GRADES if acc >= a), player=p.idx)

    def _finish(self):
        self._release_pads()
        res = [r for r in (self._result(p) for p in self.players) if r is not None]
        key = self.chart.key if self.chart is not None else ""
        if res:
            practice = self.loop is not None or self.autoplay or self.players[0].practice_run
            out = dict(players=res, mode=self.mode, practice=practice, winner=None)
            if self.mode == "duel" and len(res) > 1 and res[0]["score"] != res[1]["score"]:
                out["winner"] = max(res, key=lambda r: r["score"])["player"]
            for r in res:
                r["old_best"] = self.scores.best(key, self.score_mode, r["diff"])
                r["best"] = bool(len(self.players) == 1 and r["whole"] and not out["practice"]
                                 and self.scores.put(key, self.score_mode, r["diff"], r))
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
        # The engine caps dt for animation. Input stamps and the song clock
        # keep advancing through a slow frame, including a chart load.
        elapsed = max(0., now - self.g_now)
        self.g_now = now
        self.duck *= math.exp(-dt / 1.6)
        self.blind *= math.exp(-dt / 0.3)
        self.dip *= math.exp(-dt / 0.25)
        for p in self.players:
            p.flash *= math.exp(-dt / 0.22)
        if song is None or song_t is None:
            if self.running:
                self._stop_guide()
            if self.chart is not None and song is not self._song:
                self._finish()
            self.running = False
            self.status = ("unknown" if song_key and song is None else "waiting") if self.chart is None else "paused"
        else:
            replay = self._ended and song_t < self.gt - .35
            line, hook = self._chart_sources(song)
            arrived = not self._ended and (line is not self._timeline or hook is not self._hook_track)
            refresh = arrived and (self.mode in DETAILED or (self.chart is not None and not len(self.chart.t)))
            if song is not self._song or self.chart is None or replay or refresh:
                self._finish()
                self._load(song, song_key)
                self.gt = song_t
                self.running = False
                self._skip_to(song_t)
            elif arrived and self.mode == "along":
                chart = self._chart_for(song)
                p = self.players[0]
                audible = max(song_t, self.gt) - self.offset
                shown = p.chart.t.searchsorted(audible + p.chart.lead)
                if chart.pad_map is not None:
                    untouched = not p.chart.visits and np.all(p.chart.state[:shown] == SKIPPED)
                    p.chart = chart.fresh() if untouched else p.chart.update_ahead(chart, audible)
                    if untouched or not shown:
                        self._skip_to(song_t)
                    self._prepare_sound(p.chart)
            elif arrived and self.mode in ("pads", "kit", "keys", "duel"):
                # The loader runs in the background. Never reset a combo or
                # change a note under someone's fingers when it finishes.
                chart = self._chart_for(song)
                for p in self.players:
                    p.chart = p.chart.update_ahead(chart, self.gt - self.offset)
                self._prepare_sound(chart)
            pred = self.gt + (elapsed if self.running else 0.0)
            err = song_t - pred
            if abs(err) > 0.35:                       # a seek (or the clock found its place)
                if (self.mode in GUIDED or self.mode in DETAILED) and err < 0:
                    self.players[0].practice_run = True
                self.gt = song_t
                self._skip_to(song_t)
            elif not self.running:
                self.gt = song_t                      # resume at the player's actual position
            else:
                # Smooth small clock corrections at the same rate at any FPS.
                self.gt = pred + err * (1. - math.exp(-elapsed / .20))
            self.running = True
            self.status = "playing"
            self._find_scale(now)
            if self.mode in GUIDED and self.chart is not None:
                p, c = self.players[0], self.chart
                t = self.gt - self.offset
                if self.autoplay:
                    p.practice_run = True
                if c.teaching != self.teaching:
                    self._stop_guide()
                    p.practice_run = True
                    p.guide_next = int(c.t.searchsorted(t))
                    c.plan_lessons(p.guide_next, self.teaching)
                if self.teaching and self.calib is None and c.riffs:
                    self._teach(now, p, c, t)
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
                    if c.mode in GUIDED and c.optional[i]:
                        c.state[i] = SKIPPED
                        i += 1
                        continue
                    c.state[i] = MISSED
                    p.holds_all += int(c.dur[i] > 0)
                    p.counts[MISSED] += 1
                    if c.mode not in GUIDED:
                        self.duck = min(1.0, self.duck + 0.5)
                    if self.mode in DETAILED:
                        self.dip = 1.
                    if p.combo >= 5:
                        p.judge = (now, MISSED, int(c.lane[i]), 0.0)
                        self.dip = 1.0
                    p.combo = 0
                i += 1
            p.next_miss = i
            heat = max(heat, 1.0 if p.show > 0 else min(1.0, p.combo / 40.0))
        if self.mode == "band":
            self._team_bonus()
        self.heat += (heat - self.heat) * min(1.0, dt * 2.0)
        c = self.chart
        if self.loop is not None:                     # practice: back to the start of the part
            a, b = self.loop
            if self.gt > b + 6.0:
                self.loop = None
                self.say("This player doesn't let RAVE jump back")
            elif self.gt > b and now - self._seek_t > 4.0:
                self.seek_to, self._seek_t = max(0.0, a - 2.5), now
            if self.loop is not None:
                return
        # A long instrumental break or an unlearned outro is room to keep playing.
        # An empty chart must stay live for free play and key detection.
        if not any(len(p.chart.t) for p in self.players):
            return
        finish_at = c.end - .05
        if c.mode not in GUIDED and c.mode not in DETAILED:
            finish_at = min(finish_at, c.t[-1] + c.dur[-1] + self.offset + 2.5)
        if self.gt >= finish_at:
            end = c.end
            self._finish()
            self._ended = True
            for p in self.players:
                p.chart = Chart(c.key, c.title, c.diff, [], [], [], end, lanes=c.lanes, mode=c.mode,
                                scale=c.scale if c.own_scale else None, led=c.led, pad_map=c.pad_map)

    def _set_volume(self):
        """A missed note turns the music player down, a hit brings it back (one player only: two
        would turn each other's music down)."""
        on = (self.mode not in GUIDED and self.s.get("game_duck", True) and len(self.players) == 1 and self.running and self.calib is None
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
            if float(p.flash.max()) < 0.02 or (p.chart is None and self.mode not in GUIDED):
                continue
            out = img.copy() if out is None else out
            nl = MODES[self.mode]["lanes"]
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
        # Cover slow frames but stop extrapolating if the clock freezes.
        return self.gt + (min(.35, max(0.0, now - self.g_now)) if self.running else 0.0) - self.offset
