"""Play Along attack timing from the original capture, in 10 ms hops."""
from __future__ import annotations

import numpy as np

from .analysis import F_HI, F_LO, HOP_RATE, NB

_EDGES = np.geomspace(F_LO, F_HI, NB + 1)[1:-1]
_SEARCH = {"bass": 8, "mix": 6, "live": 5}


def bass_phrases(line, origin):
    """Where the bass carries the tune, use the isolated bassline.

    A sustained root under a guitar is not a solo. Require foreground
    level, several clear pitches and movement beyond a semitone. Reject
    very short pitch flickers from the long bass analysis window.
    """
    if not line or not line.stem_levels.events:
        return
    phrase = []
    for e in line.bass.events:
        if e.confidence < .68 or e.end - e.start < .155 or not 24 <= e.midi <= 55:
            continue
        mid = (e.start + e.end) * .5
        level = line.stem_levels.at(mid)
        if not level or not level.levels:
            continue
        vocal, bass, drums, other = level.levels
        voice = line.voices.at(mid)
        if ((voice and voice.label in ("Vocal", "Silence"))
                or bass < max(-47, vocal + 8, other + 6, drums - 12)):
            continue
        a, b = round((e.start-origin)*HOP_RATE), round((e.end-origin)*HOP_RATE)
        if phrase and a - phrase[-1][1] > 45:
            yield from _moving(phrase)
            phrase = []
        if phrase:
            prev, end, m, w = phrase[-1]
            if a - end <= 12 and (e.midi == m or (abs(e.midi-m) == 1 and b-a <= 20)):
                phrase[-1] = prev, b, m, w
                continue
        phrase.append((a, b, e.midi, e.confidence))
    yield from _moving(phrase)


def _moving(phrase):
    if len(phrase) < 5:
        return
    pitches = [m for _, _, m, _ in phrase]
    steps = [abs(m-n) for m, n in zip(pitches, pitches[1:])]
    if sum(2 <= d <= 12 for d in steps) < max(3, len(steps) * .5):
        return
    if sum(b-a < 20 for a, b, _, _ in phrase) > len(phrase) / 3:
        return
    yield from phrase


def restrike(song, note):
    """A strong drop then a new attack in the same frequency band."""
    bands = getattr(song, "bands", None)
    if bands is None:
        return True
    a = note.start
    band = np.searchsorted(_EDGES, 440. * 2 ** ((note.pitch-69) / 12))
    levels = bands[max(0, a-6):a+6, band]
    return len(levels) >= 9 and int(max(levels[-5:])) - int(min(levels[:6])) >= 100


def locate(song, events):
    """Refine candidate starts, never create a new note from a drum hit.

    The stored spectrum uses a trailing 43 ms Hann window, ending at
    hop i+1. Compare two frames either side of its centre. Require the
    pitch's own frequency to rise above the neighbouring broadband flux.
    On a legato change without a clear rise keep the pitch boundary.
    """
    bands = getattr(song, "bands", None)
    if bands is None or not events or len(bands) < 12 or not bands.any():
        return events
    starts = np.array([e.start for e in events])
    pitch = np.array([e.pitch for e in events])
    bass = np.array([e.source == "bass" for e in events])
    freq = 440. * np.exp2((pitch-69) / 12)
    fundamental = np.searchsorted(_EDGES, freq)
    support = np.searchsorted(_EDGES, freq * 2.)
    # Bass events can arrive up to two 40 ms frames before the pluck.
    # The separated leads have a much shorter analysis window.
    radius = np.array([_SEARCH.get(e.source, 4) for e in events])
    delta = np.arange(-8, 9)
    at = starts[:, None] + delta
    flux = bands[4:].astype(np.float32) - bands[:-4]
    broadband = np.maximum(0., flux[:, 6:]).mean(axis=1)
    row = np.clip(at-1, 0, len(flux)-1)
    base = flux[row, fundamental[:, None]]
    upper = flux[row, support[:, None]]
    rise = base - broadband[row] + .45 * np.maximum(0., upper - broadband[row])
    score = rise - np.abs(delta) * 7
    score[(np.abs(delta) > radius[:, None]) | (at < 1) | (at+3 >= len(bands))] = -np.inf
    best = score.argmax(axis=1)
    result = []
    for i, e in enumerate(events):
        k = best[i]
        value = score[i, k]
        start = int(at[i, k])
        weight = e.weight
        if value >= 55 and start + 8 <= e.end and base[i, k] >= 38:
            e = e._replace(start=start)
            weight += min(.09, value / 1600)
        elif value < 22 and e.end - e.start < 17:
            weight -= .20
        result.append(e._replace(weight=float(weight)))
    return sorted(result)
