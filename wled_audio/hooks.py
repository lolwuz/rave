"""Choose a single playable hook for Play Along. Times are capture hops.

The same song can have a live pitch trace, overlapping spectral notes, and
separate vocal and instrumental leads. Find recurring passages in those
observations before choosing a line, then simplify that line for the player.
"""
from __future__ import annotations

from bisect import bisect_left
from collections import Counter, defaultdict
from typing import NamedTuple

import numpy as np

from .analysis import HOP_RATE
from .hook_attacks import bass_phrases, locate, restrike
from .musical_timeline import PITCHES
from .play_along import PadMap, _notes, assign_pads


class Attack(NamedTuple):
    start: int
    end: int
    pitch: int
    weight: float
    source: str


def _mix_weight(line, e, voice):
    """Distinguish a lead from the bass, its harmonics and stray partials.
    A key estimate is a soft preference only. Keep chromatic fills possible.
    """
    m = e.midi
    score = e.confidence - .025 * max(0, 56 - m, m - 78)
    if voice and voice.label == "Vocal":
        score -= .025 * max(0, m - 72)
    bass = line.bass.at(e.start + .04)
    if bass and m - bass.midi in (0, 12, 19, 24):
        score -= .13 if m <= 60 else .06
    key = line.keys.at(e.start)
    if key and key.confidence > .55:
        root, _, mode = key.label.partition(" ")
        if root in PITCHES and mode in ("minor", "major"):
            scale = (0, 2, 3, 5, 7, 8, 10) if mode == "minor" else (0, 2, 4, 5, 7, 9, 11)
            if (m - PITCHES.index(root)) % 12 not in scale:
                score -= .16 * key.confidence
    return score


def _candidates(song):
    """Use the best available evidence within each phrase. A breath between
    words is room for the player, not a cue to switch to a backing chord.
    """
    line = getattr(song, "timeline", None)
    length = round((song.end - song.pos0) * HOP_RATE)
    covered = np.zeros(max(0, length), bool)
    events = []
    for a, b, m, confidence in bass_phrases(line, song.pos0):
        events.append(Attack(a, b, m, confidence + .20, "bass"))
        covered[max(0, a-10):b+10] = True
    # A verified download can supply the opening phrases before the
    # complete timeline (instruments, transcription etc.) is available.
    lead = getattr(song, "hook_track", None) or (line.melody if line else None)
    if lead:
        foreground = covered.copy()
        singing = np.zeros_like(covered)
        for e in lead.events:
            if not (e.label in ("vocal", "instrumental") and 40 <= e.midi <= 92 and e.confidence >= .55):
                continue
            a, b = round((e.start - song.pos0) * HOP_RATE), round((e.end - song.pos0) * HOP_RATE)
            if not 0 <= a < length or b - a < 9:
                continue
            voice = line.voices.at((e.start + e.end) * .5) if line else None
            if voice and voice.label == "Silence":
                continue
            vocal = e.label == "vocal"
            if vocal and voice and voice.label == "Instrumental":
                continue
            if not vocal and foreground[a]:
                continue
            weight = e.confidence + (.42 if vocal else .18)
            events.append(Attack(a, b, e.midi, weight, e.label))
            covered[max(0, a-18):b+18] = True
            if vocal and e.confidence >= .67:
                singing[max(0, a-9):b] = True
        # A quick accompaniment can accrue more attacks than the words
        # it accompanies. Let the singer finish before following the reply.
        events = [e for e in events if e.source == "vocal" or not singing[e.start]]

    # A pitch shared by the recorder and the drum-free mix is a better
    # candidate than either alone. Keep the more precise recorded attack.
    live = defaultdict(list)
    held = set()
    for a, b, m, power in _notes(song, "expert"):
        if not (0 <= a < length and b > a) or covered[a]:
            continue
        if line:
            voice = line.voices.at(song.pos0 + a/HOP_RATE)
            if voice and voice.label == "Silence":
                continue
        # A nearby broadband attack can shift the beginning of a short
        # pitch run forward, leaving only a few frames of actual evidence.
        strength = min(1., power / min(25, b-a) / 120) * min(1., (b-a) / 10)
        live[m].append(len(events))
        events.append(Attack(a, b, m, strength, "live"))
    if line:
        for e in line.notes.events:
            if e.confidence < .55 or not 48 <= e.midi <= 88 or e.end-e.start < .11:
                continue
            a, b = round((e.start - song.pos0) * HOP_RATE), round((e.end - song.pos0) * HOP_RATE)
            if not 0 <= a < length or covered[a]:
                continue
            voice = line.voices.at(e.start)
            if voice and voice.label == "Silence":
                continue
            indices = live[e.midi]
            # A long tone can lose first place in the live pitch tracker
            # without stopping. Treat a return inside the same continuous
            # spectral note as a re-strike only with a fresh attack.
            if b - a >= 55:
                first = bisect_left(indices, a+10, key=lambda i: events[i].start)
                stop = bisect_left(indices, b, key=lambda i: events[i].start)
                for j in reversed(indices[first:stop]):
                    note = events[j]
                    if restrike(song, note):
                        # Split the spectral hold at the proven attack.
                        # Otherwise the first note hides the re-strike as
                        # an overlapping duplicate in the path search.
                        events[j] = note._replace(end=max(note.end, b))
                        b = note.start
                    else:
                        held.add(j)
            j = bisect_left(indices, a-7, key=lambda i: events[i].start)
            if j < len(indices) and events[indices[j]].start <= a+7:
                match = indices[j]
                note = events[match]
                events[match] = note._replace(weight=max(note.weight, e.confidence + .18), end=max(b, note.end))
                continue
            weight = _mix_weight(line, e, voice)
            events.append(Attack(a, b, e.midi, weight, "mix"))
    return sorted(e for i, e in enumerate(events) if i not in held)


def _recurrence(events):
    """Vote for passages with a common time shift across the whole song.

    Pair equal pitches. Along a repeated passage the delay to its echo
    stays nearly constant, even with extra notes in either performance.
    Use staggered buckets for small timing differences. A held chord or a
    single pulsing pitch doesn't count. Never synthesize a missing attack.
    """
    votes = np.zeros(len(events))
    by_pitch = defaultdict(list)
    for i, e in enumerate(events):
        if e.weight >= .60 and e.end - e.start >= 10:
            by_pitch[e.pitch].append(i)
    pairs = []
    for group in by_pitch.values():
        if len(group) < 2:
            continue
        # Bound work for long songs with one very common backing pitch.
        indices = np.asarray(group)
        for part in np.array_split(indices, (len(indices) + 319) // 320):
            i, j = np.triu_indices(len(part), 1)
            pairs.append((part[i], part[j]))
    if not pairs:
        return votes
    times = np.array([e.start for e in events])
    pitch = np.array([e.pitch for e in events])
    left, right = np.concatenate(pairs, axis=1)
    delay = times[right] - times[left]
    far = delay >= 75
    left, right, delay = left[far], right[far], delay[far]
    if len(left) < 3:
        return votes
    for shift in (0, 5):
        lag = (delay + shift) // 10
        order = np.lexsort((left, lag))
        i, j, lag = left[order], right[order], lag[order]
        onset, midi = times[i], pitch[i]
        # A chord can hide a melody moving above a static bass. Look
        # past a simultaneous match and credit only the moving pitches.
        moves = np.zeros(len(i), bool)
        joined = np.zeros(len(i), bool)
        for k in (1, 2):
            dt = onset[k:] - onset[:-k]
            step = abs(midi[k:] - midi[:-k])
            link = (lag[k:] == lag[:-k]) & (dt >= 10) & (dt <= 100) & (step > 0) & (step <= 7)
            moves[k:] |= link
            joined[:-k] |= link
        breaks = np.flatnonzero((np.diff(lag) != 0) | (np.diff(onset) > 100)) + 1
        starts = np.r_[0, breaks]
        count = np.add.reduceat(moves, starts)
        weight = np.repeat(np.minimum(1., count / 5) * (count >= 3), np.diff(np.r_[starts, len(i)]))
        weight *= moves | joined
        np.maximum.at(votes, i, weight)
        np.maximum.at(votes, j, weight)
    return votes


def _trace(events):
    """Best path through competing notes. A rest resets the cost of a leap.
    Sustains compete with all the little notes they would otherwise obscure.
    """
    repeat = _recurrence(events).tolist()
    scores, back = [], []
    best = rested = -1
    first = 0
    for i, (a, b, m, strength, source) in enumerate(events):
        while first < i and a - events[first].start >= 95:
            if rested < 0 or scores[first] > scores[rested]:
                rested = first
            first += 1
        parent = rested
        value = scores[rested] if rested >= 0 else 0.
        for j in range(i - 1, first - 1, -1):
            prev = events[j]
            dt = a - prev.start
            if dt < 9 or scores[j] <= value:
                continue
            gap = a - prev.end
            jump = abs(m - prev.pitch)
            if jump == 0 and gap < -3:
                continue
            # Stay with one singer or instrument through a phrase.
            leap = 0 if source == prev.source == "bass" and jump == 12 else max(0, min(12, jump) - 5)
            cost = .035 * jump + .14 * leap
            if source != prev.source and (source in ("vocal", "instrumental") or
                                          prev.source in ("vocal", "instrumental")):
                cost += .68
            cost *= max(0., min(1., (75 - gap) / 55))
            cost += .018 * max(0, -gap - 4) + .032 * max(0, 20 - dt)
            if not jump:
                cost += .12
            if scores[j] - cost > value:
                parent, value = j, scores[j] - cost
        duration = min(45, b - a)
        reward = 1.85 * (strength - .64) + .015 * (duration - 12) + .59 * repeat[i]
        scores.append(value + reward)
        back.append(parent)
        if scores[i] > (scores[best] if best >= 0 else 0.):
            best = i

    notes = []
    while best >= 0:
        a, b, m, w, _ = events[best]
        notes.append((a, b, m, w + .42 * repeat[best]))
        best = back[best]
    return notes[::-1]


def _trim_fills(notes):
    """Keep the shared hook when a return adds a passing note.

    Compare moving four-note figures with a single optional ornament.
    Require a complete rendition elsewhere. Protect every note of that
    rendition and never delete a sustained or stronger attack.
    """
    figures = defaultdict(list)
    for i in range(len(notes) - 3):
        a, _, m, _ = notes[i]
        if notes[i+3][0] - a > 300:
            continue
        shape = tuple(notes[k][2] - m for k in range(i+1, i+4))
        if any(shape):
            figures[shape].append(i)
    protect, omit = set(), set()
    # A short note that recurs at the same place in another performance
    # is part of the figure, even if a third return leaves it out.
    for matches in figures.values():
        for i in matches:
            for other in matches:
                if other < i+4 or notes[other][2] != notes[i][2]:
                    continue
                delay = notes[other][0] - notes[i][0]
                if all(abs(notes[other+n][0] - notes[i+n][0] - delay) <= 7 for n in (1, 2, 3)):
                    protect.update(range(i, i+4))
                    protect.update(range(other, other+4))
                    break
    for i in range(len(notes) - 4):
        a, _, m, _ = notes[i]
        span = notes[i+4][0] - a
        if span > 300 or not omit.isdisjoint(range(i, i+5)):
            continue
        for j in range(i+1, i+4):
            start, end, _, w = notes[j]
            if j in protect or end - start >= 28 or w > max(notes[j-1][3], notes[j+1][3]):
                continue
            keep = [k for k in range(i+1, i+5) if k != j]
            shape = tuple(notes[k][2] - m for k in keep)
            for other in figures.get(shape, ()):
                if i-3 <= other <= i+4 or not omit.isdisjoint(range(other, other+4)):
                    continue
                origin = notes[other][0]
                ratio = span / (notes[other+3][0] - origin)
                if .85 <= ratio <= 1.15 and all(abs(notes[k][0] - a - ratio * (notes[other+n][0] - origin)) <= 7
                                                 for n, k in enumerate(keep[:2], 1)):
                    protect.update(range(other, other+4))
                    protect.update([i, *keep])
                    omit.add(j)
                    break
            if j in omit:
                break
    return [note for i, note in enumerate(notes) if i not in omit]


def _simplify(notes, diff):
    """Keep salient attacks and melodic turning points. Never quantize."""
    gap, minimum = {"beginner": (48, .85), "easy": (30, .77), "normal": (18, .70),
                    "hard": (12, .60), "expert": (9, .0)}[diff]
    choices = []
    for i, (a, b, m, w) in enumerate(notes):
        value = w + .006 * min(45, b-a)
        if not i or a - notes[i-1][1] > 45:
            value += .15
        elif i+1 < len(notes) and (notes[i-1][2]-m) * (notes[i+1][2]-m) > 0:
            value += .07
        if value < minimum:
            continue
        choices.append((a, b, m, value))
    # Resolve a whole run together. Greedy replacement can erase both
    # outside notes of a triplet when only its middle is slightly louder.
    first = 0
    scores = [0.]
    parent = []
    for i, (a, _, _, value) in enumerate(choices):
        while first < i and choices[first][0] <= a - gap:
            first += 1
        take = scores[first] + value - minimum * .7
        parent.append(first if take > scores[-1] else None)
        scores.append(max(scores[-1], take))
    selected = []
    i = len(choices)
    while i:
        i -= 1
        if parent[i] is not None:
            selected.append(choices[i])
            i = parent[i]
    selected.reverse()
    return _trim_fills(selected) if diff in ("beginner", "easy", "normal") else selected


def _riff_hands(t, pitches, pads):
    """Fill unused pads from neighbouring phrases when the riff returns.

    Pool the neighbours relative to the first note of each occurrence,
    so a key change still teaches exactly the same fingers.
    """
    fixed = [None] * len(t)
    groups = defaultdict(list)
    for r in pads.riffs:
        groups[r.number].append(r)
    for visits in groups.values():
        first = visits[0]
        tones = {m - pitches[first.first] for m in pitches[first.first:first.stop]}
        if len(tones) < 4:
            nearby = Counter()
            for r in visits:
                root = pitches[r.first]
                for i in range(max(0, r.first-5), min(len(t), r.stop+5)):
                    if r.first <= i < r.stop:
                        continue
                    if t[r.first] - 2 <= t[i] <= t[r.stop-1] + 2 and pitches[i] - root not in tones:
                        nearby[pitches[i] - root] += 1
            for offset, count in nearby.most_common(4-len(tones)):
                if count >= 2 and all(23 <= pitches[r.first] + offset <= 92 for r in visits):
                    tones.add(offset)
        for r in visits:
            if len(tones) == 4:
                hand = tuple(sorted(pitches[r.first] + step for step in tones))
                fixed[r.first:r.stop] = [hand] * (r.stop-r.first)
            else:
                fixed[r.first:r.stop] = [pads.at(t[i]) for i in range(r.first, r.stop)]
    return fixed


def _steady(t, pitches, pads):
    """Keep familiar notes under the same fingers between taught riffs.

    At a fifth pitch, compare shifting the whole hand with replacing one
    note. Keep a few alternatives until the next notes settle the choice.
    Riffs retain their own repeatable fingering, including key changes.
    """
    fixed = _riff_hands(t, pitches, pads)
    paths = {pads.notes[0]: (0., {}, None)}
    for hand in fixed[:6]:
        if hand and pitches[0] in hand:
            paths[hand] = 0., {}, None
    for i, (at, m) in enumerate(zip(t.tolist(), pitches)):
        default = pads.at(at)
        # A scale run can start one or two notes before a hand boundary.
        # Consider preparing the next four pitches together from its start.
        upcoming = set()
        for p in pitches[i:i+8]:
            upcoming.add(p)
            if len(upcoming) == 4:
                break
        ahead = tuple(sorted(upcoming)) if len(upcoming) == 4 else default
        choices = {}
        for hand, (cost, last, path) in paths.items():
            if fixed[i]:
                options = [fixed[i]]
                # Only the taught finger is fixed. Keep unused pads when
                # they would otherwise be remapped for a single note.
                lane = fixed[i].index(m)
                if hand[lane] == m:
                    options.append(hand)
                if ahead[lane] == m:
                    options.append(ahead)
            elif m in hand:
                options = [hand, ahead]
            else:
                options = [default, ahead]
                for k in range(4):
                    options.append(tuple(sorted(hand[:k] + hand[k+1:] + (m,))))
            for new in options:
                lane = new.index(m)
                price = cost + 1.55 * (new != hand)
                if m in last and at - last[m][0] <= 4 and last[m][1] != lane:
                    price += 1.7
                if i and at - t[i-1] <= .75 and new != hand:
                    # Preserve the physical direction through a hand change.
                    # Two different pitches on the same finger feel like a
                    # repeated note even if the sound changes underneath.
                    prev = pitches[i-1]
                    if prev != m and (m-prev) * (lane-hand.index(prev)) <= 0:
                        price += 2.5
                if new not in choices or price < choices[new][0]:
                    choices[new] = price, last, path
        paths = {}
        for new in sorted(choices, key=lambda h: choices[h][0])[:5]:
            cost, last, path = choices[new]
            last = last.copy()
            last[m] = at, new.index(m)
            paths[new] = cost, last, (new, path)
    hands, path = [], next(iter(paths.values()))[2]
    while path:
        hand, path = path
        hands.append(hand)
    hands.reverse()
    changes, maps = [], [hands[0]]
    for i, hand in enumerate(hands):
        if hand != maps[-1]:
            end = t[i-1] + pads.gates[i-1]
            changes.append(max(t[i] - .45, (t[i-1] + t[i]) * .5, min(end, t[i] - .08)))
            maps.append(hand)
    return [h.index(m) for h, m in zip(hands, pitches)], PadMap(tuple(changes), tuple(maps), pads.riffs, pads.gates)


def play_hooks(song, diff, scale):
    events = _candidates(song)
    if events and not getattr(song, "timeline", None) and all(e.source == "live" and e.weight >= .85 for e in events):
        # A clean solo needs no competition between voices.
        notes = _notes(song, diff)
    else:
        notes = _simplify(_trace(locate(song, events)), diff)
    t, lanes, duration, pitches, pads = assign_pads(song, notes, scale)
    if pads and pads.changes:
        lanes, pads = _steady(t, pitches, pads)
    if len(t) and duration[-1] > 0:
        # The game ends 50 ms before the recording. Leave time to release.
        duration[-1] = min(duration[-1], max(0., song.end - .06 - t[-1]))
    return t, lanes, duration, pitches, pads
