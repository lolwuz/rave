"""Play Along follows the recorded lead, including notes between beats and rests.

Work in the recorder's 10 ms frames until the final conversion to song time.
The map is made once, so a seek, a practice loop and a live pad press all find
the same notes without having to reconstruct the preceding melody.
"""
from __future__ import annotations

from bisect import bisect_right
from collections import Counter, defaultdict
from dataclasses import dataclass

import numpy as np

from .analysis import F_HI, F_LO, HOP_RATE, NB


@dataclass(frozen=True)
class Riff:
    """One occurrence, from note index first to stop (exclusive)."""
    first: int
    stop: int
    number: int


@dataclass(frozen=True)
class PadMap:
    changes: tuple[float, ...]
    notes: tuple[tuple[int, ...], ...]
    riffs: tuple[Riff, ...] = ()
    gates: tuple[float, ...] = ()  # sounding lengths, including short taps

    def at(self, time: float) -> tuple[int, ...]:
        return self.notes[bisect_right(self.changes, time)]


def _attacks(song, tone):
    """A second strike on the same pitch can look like one long note. Require
    a fresh rise in that note's band, so drums under a sustained lead don't
    keep asking for another strike."""
    n = len(tone)
    flags = song.flags[:n]
    onset = flags & 1 != 0
    bands = getattr(song, "bands", None)
    if bands is None:
        return np.flatnonzero(onset & (flags & 14 == 0))
    freq = 440.0 * np.exp2((np.arange(128) - 69) / 12)
    bins = np.searchsorted(np.geomspace(F_LO, F_HI, NB + 1)[1:-1], freq)
    levels = bands[np.arange(n), bins[tone]].astype(np.int16)
    window = np.lib.stride_tricks.sliding_window_view(np.pad(levels, (4, 3), mode="edge"), 8)
    low, high = window[:, :4].min(axis=1), window[:, 4:].max(axis=1)
    # A deep dip between two notes can be missed by the broadband detector.
    rise = high - low
    strong = (low < 65) & (rise >= 105) & (levels >= 95)
    return np.flatnonzero((onset & (rise >= 45)) | (strong & ~np.r_[False, strong[:-1]]))


def _notes(song, diff):
    tone, clarity = getattr(song, "tone", None), getattr(song, "tclr", None)
    if tone is None or clarity is None:
        return []
    n = min(len(tone), len(clarity), len(song.flags))
    clarity = clarity[:n]
    heard = (tone[:n] > 0) & (clarity > 1)
    if not heard.any():
        return []
    # A dense mix has a lower peak share than a solo. Never promote a track
    # of weak guesses to a melody just because they are all we have.
    threshold = np.clip(np.percentile(clarity[heard], 35), 55, 78)
    pitch = np.where(heard & (clarity >= 40), tone[:n], 0).astype(int)
    min_run, gap = {"beginner": (14, 48), "easy": (10, 30), "normal": (10, 16), "hard": (7, 10), "expert": (6, 9)}[diff]
    edges = np.r_[0, np.flatnonzero(np.diff(pitch)) + 1, n]
    starts, ends = edges[:-1], edges[1:]
    valid = (pitch[starts] > 0) & (ends - starts >= 4)
    runs = []
    for a, b in zip(starts[valid].tolist(), ends[valid].tolist()):
        m = int(pitch[a])
        # Bridge brief tracking losses and octave flickers, never unlearned audio.
        if len(runs) >= 2 and runs[-2][2] == m and abs(runs[-1][2] - m) == 12:
            prev = runs[-2][1]
            if a - prev < min_run and (clarity[prev:a] > 1).all():
                runs.pop()
        if runs and runs[-1][2] == m:
            prev = runs[-1][1]
            if a - prev < min_run and (clarity[prev:a] > 1).all():
                pitch[prev:a] = m
                a = runs.pop()[0]
        runs.append((a, b, m))
    attacks = _attacks(song, pitch)
    onsets = np.flatnonzero((song.flags[:n] & 1) & (clarity > 0))
    # A pitch change can be heard a few frames either side of the attack.
    # Refine it against the recording, never against a metronome.
    power = np.r_[0, np.cumsum(clarity, dtype=float)]
    candidates = []
    for a, b, m in runs:
        if b - a < min_run:
            continue
        cuts = [a]
        for i in attacks[attacks.searchsorted(a + gap):attacks.searchsorted(b - min_run, side="right")]:
            if i - cuts[-1] >= gap:
                cuts.append(int(i))
        cuts.append(b)
        for left, right in zip(cuts, cuts[1:]):
            strength = (power[right] - power[left]) / (right - left)
            if strength < threshold:
                continue
            k = onsets.searchsorted(left)
            near = min(onsets[max(0, k - 1):k + 1], key=lambda x: abs(x - left), default=left)
            start = int(near) if abs(near - left) <= 4 else left
            weight = strength * min(25, right - left)
            if candidates and start - candidates[-1][0] < gap:
                if weight <= candidates[-1][3]:
                    continue
                candidates.pop()
            candidates.append((start, right, m, weight))
    return candidates


def _riffs(notes) -> tuple[Riff, ...]:
    """Group figures by pitch intervals and rhythm. A return may move in key
    or tempo. A different ending stays outside the common figure."""
    starts = [a for a, *_ in notes]
    pitch = [m for _, _, m, _ in notes]
    # Allow a short break for a fill before the last note of the riff.
    max_rest = 1.5 * HOP_RATE
    rests = [HOP_RATE] + [a - prev[1] for prev, a in zip(notes, starts[1:])] + [HOP_RATE]
    seeds = defaultdict(list)
    for i in range(len(notes) - 3):
        if starts[i + 3] - starts[i] > 3 * HOP_RATE or max(rests[i + 1:i + 4]) > max_rest:
            continue
        intervals = tuple(m - pitch[i] for m in pitch[i + 1:i + 4])
        if any(intervals):
            seeds[intervals].append(i)

    # Grow only matching prefixes, retaining shorter candidates too. In a
    # four-note loop played four times, favour three returns over treating
    # two loops as one eight-note phrase that returns just once.
    choices = []
    pending = [(4, group) for group in seeds.values() if len(group) > 1]
    while pending:
        size, group = pending.pop()
        if group[-1] - group[0] < size:
            continue
        rhythms = []
        for i in group:
            offsets = [a - starts[i] for a in starts[i + 1:i + size]]
            for ref, matches in rhythms:
                ratio = offsets[-1] / ref[-1]
                if .75 <= ratio <= 1.25 and all(abs(x - y * ratio) <= 8 for x, y in zip(offsets, ref)):
                    matches.append(i)
                    break
            else:
                rhythms.append((offsets, [i]))
        for _, matches in rhythms:
            if matches[-1] - matches[0] < size:
                continue
            # Prefer clean phrase boundaries to a window across two repeats.
            stop, returns, space = 0, -1, 0
            for i in matches:
                if i >= stop:
                    stop = i + size
                    returns += 1
                    space += min(HOP_RATE, rests[i]) + min(HOP_RATE, rests[stop])
            choices.append((size * returns, size, space, -matches[0], matches))
            if size < 16:
                longer = defaultdict(list)
                for i in matches:
                    j = i + size
                    if j < len(notes) and rests[j] <= max_rest:
                        longer[pitch[j] - pitch[i]].append(i)
                pending.extend((size + 1, g) for g in longer.values() if len(g) > 1)

    used = bytearray(len(notes))
    accepted = []
    for _, size, _, _, matches in sorted(choices, reverse=True):
        free = []
        for i in matches:
            if (not free or i >= free[-1] + size) and not any(used[i:i + size]):
                free.append(i)
        if len(free) >= 2:
            accepted.append((free, size))
            for i in free:
                used[i:i + size] = bytes([1]) * size
    riffs = [Riff(i, i + size, number) for number, (group, size) in enumerate(sorted(accepted), 1) for i in group]
    return tuple(sorted(riffs, key=lambda r: r.first))


def _pads(pitches, scale):
    """All the pitches in this phrase, low to high. Fill spare pads with
    neighbouring notes in the song's key, keeping the same fingers on a repeat."""
    pads = sorted(pitches)
    pcs = {m % 12 for m in scale}
    if len(pads) <= 2:
        pads.insert(0, next(m for m in range(pads[0] - 1, pads[0] - 13, -1) if m % 12 in pcs))
    while len(pads) < 4:
        pads.append(next(m for m in range(pads[-1] + 1, pads[-1] + 13) if m % 12 in pcs))
    return tuple(pads)


def melody(song, diff, scale):
    """Times, lanes, sounding lengths, MIDI pitches and the four playable notes
    at any time. There is deliberately no minimum note count or beat requirement."""
    notes = _notes(song, diff)
    if not notes and getattr(song, "timeline", None):
        notes = estimated_lead(song, diff)
    return assign_pads(song, notes, scale)


def estimated_lead(song, diff):
    """Trace one plausible voice through simultaneous notes on maps without live tone."""
    gap = {"beginner": 55, "easy": 38, "normal": 23, "hard": 15, "expert": 12}[diff]
    notes = []
    for e in song.timeline.notes.events:
        if e.confidence < .6 or not 50 <= e.midi <= 86 or e.end-e.start < .115:
            continue
        a, b = round((e.start-song.pos0)*HOP_RATE), round((e.end-song.pos0)*HOP_RATE)
        replacing = notes and a-notes[-1][0] < gap
        prev = notes[-2] if replacing and len(notes)>1 else notes[-1] if notes and not replacing else None
        score = e.confidence + .005*min(b-a, 45)
        if prev and a-prev[1] < 70:
            score -= min(.23, abs(prev[2]-e.midi)*.018)
        if replacing:
            if notes[-1][3] >= score:
                continue
            notes.pop()
        notes.append((a, b, e.midi, score))
    return notes


def assign_pads(song, notes, scale, *, hold=.4, span=4, max_hold=12., clearance=0., anchor=False):
    """Use one fingering per recurring phrase, with an optional smaller hand span."""
    if not notes:
        return [], [], [], [], None
    t = song.pos0 + np.array([a for a, *_ in notes]) / HOP_RATE
    ends = song.pos0 + np.array([b for _, b, *_ in notes]) / HOP_RATE
    ends[:-1] = np.minimum(ends[:-1], t[1:])
    # A stationary buzz can look like a minutes-long note. Bound the sample
    # the synth has to render even on an erroneous constant pitch.
    duration = np.minimum(np.minimum(ends, song.end) - t, 12.)
    gates = tuple(duration)
    duration = np.minimum(duration, max_hold)
    duration[:-1] = np.minimum(duration[:-1], np.diff(t) - clearance)
    duration[duration < hold - 1e-6] = 0.
    pitches = [m for _, _, m, _ in notes]
    riffs = _riffs(notes)
    limits = {r.first: r.stop for r in riffs}
    if len(set(pitches)) <= span:
        # A small melody can keep the same pads throughout, unless the
        # fingering has to follow a riff up or down into a different key.
        roots = {}
        if all(roots.setdefault(r.number, pitches[r.first]) == pitches[r.first] for r in riffs):
            limits.clear()
    # A two-note ostinato should keep the middle fingers even if an
    # occasional passing note makes the full song span five pitches.
    home = ()
    if anchor:
        common = Counter(pitches).most_common(2)
        if len(common) == 2 and sum(n for _, n in common) >= .68 * len(pitches):
            home = _pads({m for m, _ in common}, scale)
    lanes, changes, maps = [], [], []
    i = riff_end = 0
    while i < len(t):
        # Start a new hand position at a returning riff or a fifth distinct
        # pitch. Keep one position through rests while the notes still fit.
        if i in limits:
            riff_end = limits[i]
        limit = riff_end if i < riff_end else len(t)
        j, used = i, set()
        while j < limit:
            if j > i and j in limits:
                break
            if pitches[j] not in used and len(used) == span:
                break
            used.add(pitches[j])
            j += 1
        pads = home if home and used.issubset(home) else _pads(used, scale)
        if not maps or maps[-1] != pads:
            if maps:
                change = max(t[i] - .45, (t[i - 1] + t[i]) * .5)
                changes.append(max(change, min(ends[i - 1], t[i] - .08)))
            maps.append(pads)
        lanes.extend(pads.index(m) for m in pitches[i:j])
        i = j
    return t, lanes, duration, pitches, PadMap(tuple(changes), tuple(maps), riffs, gates)
