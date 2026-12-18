"""Choose a playable part from attacks in the recording, in player seconds.

The beat and bar lines help rank notes and limit density. They never supply
a target time. Keep pitch, attack and release together through selection.
"""
from __future__ import annotations

import numpy as np

from .analysis import F_HI, F_LO, HOP_RATE, NB
from .drums import bar_places
from .play_along import _notes, _riffs, estimated_lead


def _attacks(song):
    """10 ms attack frames and their brightness, also for maps without pitch."""
    flags = song.flags
    hits = np.flatnonzero(flags & 1)
    if not len(hits):
        return hits, np.zeros(0), np.zeros(0)
    # A rise in the middle bands gives a better timing cue for a guitar or
    # a voice than the kick that might be playing underneath it.
    edges = np.geomspace(F_LO, F_HI, NB + 1)
    hz = np.sqrt(edges[1:] * edges[:-1])
    bands = song.bands[:, (hz >= 200) & (hz < 3000)].astype(float)
    rise = np.maximum(0., bands[np.minimum(hits + 2, len(flags) - 1)] - bands[np.maximum(0, hits - 3)])
    amount = rise.sum(axis=1)
    centre = rise @ np.arange(rise.shape[1]) / np.maximum(1., amount)
    if hasattr(song, "vol"):
        # Analyzer reopens after four loud hops. The long pitch window
        # can see the note even before the first of those four hops.
        opening = ((hits >= 3) & (song.vol[hits - 1] < 10) & (song.vol[hits] >= 100)
                   & ~song.bands[hits - 1].any(axis=1))
        hits[opening] -= 3
    return hits, np.minimum(1., amount / max(1., np.percentile(amount, 85))), centre


def _lead(song, diff):
    """(start hop, end hop, MIDI pitch, weight). Prefer agreement between
    independent pitch estimates. A chord in the polyphonic map is one attack.
    """
    hits, strength, centre = _attacks(song)
    line = getattr(song, "timeline", None)
    # Resolve fast figures before simplifying for the player's difficulty.
    recorded = _notes(song, "expert" if diff == "expert" else "hard")
    model = estimated_lead(song, "expert") if line else []
    candidates = []
    for estimated, notes in ((False, recorded), (True, model)):
        for a, b, midi, weight in notes:
            if b <= a:
                continue
            # The polyphonic map uses 40 ms frames. Refine against a nearby
            # measured rise. Keep a legato change at its own pitch boundary.
            j = hits.searchsorted(a)
            if j and (j == len(hits) or a - hits[j-1] < hits[j] - a):
                j -= 1
            # Recorded weight is clarity times duration (capped at 25 hops).
            # The polyphonic estimator already returns a score around one.
            value = min(1.25, weight if estimated else weight / (70 * 25))
            if j < len(hits) and abs(hits[j] - a) <= 4:
                if strength[j] >= .2 and hits[j] < b:
                    a = int(hits[j])
                value += .24 + .36 * strength[j]
            elif not estimated and b - a < 16 and weight < 1300:
                # Short, weak pitch flicker without an attack. A note in
                # the independent polyphonic track can still carry it.
                continue
            candidates.append((a, b, midi, value))
    if not candidates:
        # Legacy maps: keep measured midrange attacks. Use brightness only
        # for fingering, never as the MIDI pitch played by the synth.
        fallback = [(int(a), int(a), -1, float(w)) for a, w in zip(hits, strength) if w >= .35]
        return fallback, dict(zip(hits, centre))

    notes = []
    for note in sorted(candidates):
        a, b, m, w = note
        if line and line.stem_levels.events:
            stem = line.stem_levels.at(song.pos0 + a / HOP_RATE)
            if stem and stem.levels:
                vocal, bass, drums, other = stem.levels
                if max(vocal, bass, other) < max(-60., drums - 23):
                    continue
        if notes and a - notes[-1][0] <= 6:
            prev = notes[-1]
            if prev[2] == m:
                start = a if w > prev[3] else prev[0]
                notes[-1] = (start, max(b, prev[1]), m, max(w, prev[3]) + .45)
            elif w > prev[3]:
                notes[-1] = note
        else:
            notes.append(note)
    return notes, {}


def _lanes(notes, span, lanes, brightness):
    """Ascending fingering within a phrase. Repeated riffs keep their fingers,
    including transpositions. Larger ranges share pads in pitch order."""
    values = np.array([brightness[a] if m < 0 else m for a, _, m, _ in notes])
    cuts = {0, len(notes)}
    for riff in _riffs(notes):
        cuts.update((riff.first, riff.stop))
    for j in range(1, len(notes)):
        if notes[j][0] - notes[j-1][1] > HOP_RATE:
            cuts.add(j)
    cuts = sorted(cuts)
    result = np.empty(len(notes), int)
    for i, j in zip(cuts, cuts[1:]):
        v = values[i:j]
        # Small hooks keep one lane per distinct pitch.
        pitches, ranks = np.unique(v, return_inverse=True)
        if len(pitches) <= span:
            result[i:j] = ranks + (lanes - len(pitches)) // 2
        else:
            # Ignore extreme octave jumps when estimating the register.
            lo, hi = np.percentile(v, [10, 90])
            if hi == lo:
                lo, hi = pitches[0], pitches[-1]
            pos = np.clip((v - lo) / (hi - lo), 0., 1.)
            result[i:j] = (lanes - span) // 2 + np.rint(pos * (span - 1)).astype(int)
    return result


def pad_notes(song, diff, cfg, lanes, drums, prefer_drums):
    """Rows of time, lane, duration, pitch and drum kind. In Auto, change
    parts by phrase and leave room for the lead's sustains. Tune plays solo.
    """
    notes, brightness = _lead(song, diff)
    percussion = [(t, l, 0., 0, k) for t, l, k in zip(*drums)] if drums is not None else []
    if not notes:
        return percussion
    beats = np.asarray(song.beats, float)
    beat = float(np.median(np.diff(beats))) if len(beats) > 1 else .5
    hops, ends, pitch, weight = map(np.array, zip(*notes))
    t = song.pos0 + hops / HOP_RATE
    end = np.minimum(song.pos0 + ends / HOP_RATE, song.end)
    drum_t = np.array([row[0] for row in percussion])
    bar, place, group, total, seconds = bar_places(song, np.r_[t, drum_t])
    ix = bar[:len(t)]
    # Give a recurring rhythm priority, without copying hits into a rest.
    cell = (group * 32 + place)[:len(t)]
    frequency = np.bincount(cell)[cell] / total[:len(t)]
    weight *= 1. + .3 * np.minimum(1., frequency)
    if len(beats):
        k = beats.searchsorted(t)
        err = np.minimum(abs(t - beats[np.maximum(0, k-1)]), abs(t - beats[np.minimum(k, len(beats)-1)]))
        weight *= np.where(err < .055, 1.35 if diff in ("easy", "beginner") else 1.12, 1.)
    # Select strong attacks first. Thinning must not slide ornaments onto
    # adjacent beats or turn the release of a long note into a fresh strike.
    counts = np.zeros(len(seconds), int)
    limit = np.maximum(1, np.rint(cfg["rate"] * seconds).astype(int))
    chosen = np.zeros(len(t), bool)
    gap = cfg["gap"]
    left, right = t.searchsorted(t - gap + 1e-6), t.searchsorted(t + gap - 1e-6)
    for j in np.argsort(-weight, kind="stable"):
        if counts[ix[j]] >= limit[ix[j]] or np.any(chosen[left[j]:right[j]]):
            continue
        chosen[j] = True
        counts[ix[j]] += 1

    if len(drum_t):
        # Decide once per two bars. A few stray pitches over a strong drum
        # pattern shouldn't cause a constant switch of instrument.
        phrase = (ix + 1) // 2
        drum_phrase = (bar[len(t):] + 1) // 2
        size = len(seconds) // 2 + 1
        pulse = np.bincount(drum_phrase, minlength=size)
        lead = np.bincount(phrase[chosen], weights=np.minimum(weight[chosen], 1.5), minlength=size)
        follow = (pulse == 0) | (lead >= np.maximum(2., pulse * (1.4 if prefer_drums else .72)))
        chosen &= follow[phrase]
    js = np.flatnonzero(chosen)
    if not len(js):
        return percussion

    fingers = _lanes([notes[j] for j in js], min(lanes, cfg["span"]), lanes, brightness)
    starts = t[js]
    lengths = np.minimum(end[js] - starts, cfg["hold_max"] * beat)
    lengths[:-1] = np.minimum(lengths[:-1], np.diff(starts) - .10)
    lengths[lengths < max(.4, .85 * beat)] = 0.
    rows = [(a, l, d, pitch[j], 3) for a, l, d, j in zip(starts, fingers, lengths, js)]
    if not percussion:
        return rows

    # In a melody phrase, play percussion only in a genuine break, or as
    # a second pad when an accented drum and the lead actually strike together.
    stop = starts + lengths
    pos = starts.searchsorted(drum_t)
    prev, nxt = np.maximum(0, pos - 1), np.minimum(len(js) - 1, pos)
    room = np.where(follow[drum_phrase], max(gap, beat * .8), gap)
    free = ((pos == 0) | (drum_t - stop[prev] >= room)) & ((pos == len(js)) | (starts[nxt] - drum_t >= room))
    rows.extend(percussion[j] for j in np.flatnonzero(free))
    count = int(cfg["chords"] * len(js))
    if count:
        for i in np.argsort(-weight[js], kind="stable"):
            if not count:
                break
            a = starts[i]
            k = drum_t.searchsorted(a - .03)
            if (lengths[i] or k == len(drum_t) or drum_t[k] > a + .03 or percussion[k][4] > 1
                    or fingers[i] == percussion[k][1]):
                continue
            rows.append((a, percussion[k][1], 0., 0, percussion[k][4]))
            count -= 1
    return sorted(rows)
