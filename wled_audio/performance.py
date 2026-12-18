"""Playable parts derived from the same clock as the visualizer."""
from __future__ import annotations

from bisect import bisect_left
import numpy as np

from .play_along import PadMap, assign_pads, estimated_lead, _notes

EMPTY = ([], [], [], [], None)
BASS_SCALE = (28, 31, 33, 36, 38)
# Minimum gap, confidence, minimum sounding time, playable lanes per phrase.
LEVELS = {"beginner": (.68, .80, .19, 2), "expert": (.12, .5, .08, 4),
          "easy": (.43, .73, .155, 2), "normal": (.26, .63, .115, 3), "hard": (.15, .55, .095, 4)}


def bass_part(song, diff):
    """Thin competing notes by musical weight. Never move a target onto the grid."""
    line = song.timeline
    if not line.bass.events:
        return EMPTY
    gap, confidence, length, span = LEVELS[diff]
    beats = song.beats
    def accent(t):
        j = bisect_left(beats, t)
        return any(abs(b-t) < .068 for b in beats[max(0,j-1):j+1])

    # Collapse brief octave flicker inside a sustain. Preserve a new attack
    # supported by the drum track, or by a short gap in the bass part.
    notes = []
    for e in line.bass.events:
        if e.confidence < confidence or e.end-e.start < length:
            continue
        a, b = round((e.start-song.pos0)*100), round((e.end-song.pos0)*100)
        if b <= a:
            continue
        beat = accent(e.start)
        kick = any(d.label == "kick" and d.confidence >= .55 and abs(d.start-e.start) <= .065
                   for d in line.drums.between(e.start-.065, e.start+.066))
        weight = e.confidence + .55 * min(.6, e.end-e.start) + .27 * beat + .18 * kick
        if notes:
            prev = notes[-1]
            if (a-prev[1] <= 2 and not (kick or beat) and
                    (prev[2] == e.midi or (abs(prev[2]-e.midi) == 12 and b-a <= 20))):
                prev[1] = max(prev[1], b)
                continue
        notes.append([a, b, e.midi, weight])
    if not notes:
        return EMPTY
    # Retain the strongest attacks first. A small fixed exclusion window
    # prevents one fast ornament from shifting the entire phrase.
    occupied = bytearray(round((song.end-song.pos0)*100)+2)
    radius = round(100*gap)
    picked = []
    for note in sorted(notes, key=lambda n: -n[3]):
        a = note[0]
        if occupied[a]:
            continue
        lo, hi = max(0, a-radius+1), min(len(occupied), a+radius)
        occupied[lo:hi] = b"\1" * (hi-lo)
        picked.append(note)
    picked.sort()
    return assign_pads(song, picked, BASS_SCALE, span=span, hold=.52, max_hold=4., clearance=.095, anchor=True)


def vocal_part(song, diff, scale):
    """Rhythm of the stored lead within sustained vocal passages. Never score words."""
    line = song.timeline
    notes = []
    if sum(e.end-e.start for e in line.voices.events if e.label=="Vocal") < .06*(song.end-song.pos0):
        return EMPTY
    for note in _notes(song, diff) or estimated_lead(song, diff):
        v = line.voices.at(song.pos0 + note[0]/100)
        if v and v.label == "Vocal" and v.confidence >= .55 and v.end-v.start >= .45:
            notes.append(note)
    return assign_pads(song, notes, scale, clearance=.075)


def harmony_part(song, diff):
    """Four ascending chord tones for improvisation with root and dyad targets."""
    changes, maps, t, lanes, lengths, pitches = [], [], [], [], [], []
    for e in song.timeline.chords.events:
        if e.confidence < (.5 if diff == "beginner" else .32) or len(e.tones) < 3 or e.end-e.start < .38:
            continue
        if t and e.start - t[-1] < (.84 if diff == "beginner" else .38):
            continue
        root = 54 + (e.tones[0]-6) % 12
        offsets = sorted(set((p-e.tones[0]) % 12 for p in e.tones))
        if len(offsets) < 3:
            continue
        pads = tuple(root+i for i in (offsets+[12])[:4])
        if maps and pads == maps[-1] and e.start <= t[-1]+.5:
            continue
        if maps:
            changes.append(e.start)
        maps.append(pads)
        pair = diff == "hard" or (diff == "normal" and e.end-e.start >= 1.15)
        shape = (0, 1 if e.inversion else 2) if pair else (0,)
        if diff == "expert":
            shape = (0, 1, 2) if e.end-e.start >= .85 else (0, 2)
        for lane in shape:
            t.append(e.start)
            lanes.append(lane)
            pitches.append(pads[lane])
            lengths.append(min(3., e.end-e.start-.14) if e.end-e.start >= .72 else 0.)
    return (t, lanes, lengths, pitches, PadMap(tuple(changes), tuple(maps))) if t else EMPTY


def guided_part(song, diff, mode, scale):
    if getattr(song, "timeline", None) is None:
        return EMPTY
    if mode == "bass":
        return bass_part(song, diff)
    if mode == "harmony":
        return harmony_part(song, diff)
    return vocal_part(song, diff, scale)


def director_part(song, diff, drums, lead):
    """Hand off at phrase boundaries. Keep a minimum rest between different parts."""
    line = song.timeline
    bass = bass_part(song, diff)
    tracks = {
        "Bass": [(t, l, d, p, 3) for t,l,d,p in zip(*bass[:4])],
        "Lead": [(t, l, d, p, 3) for t,l,d,p in zip(*lead[:4])],
        "Drums": [(t, l, 0., 0, k) for t,l,k in zip(*drums)],
    }
    starts = {k: [r[0] for r in v] for k,v in tracks.items()}
    cuts = [song.pos0]
    for e in line.structure.events:
        if e.start - cuts[-1] >= 5:
            cuts.append(e.start)
    cuts.append(song.end)
    out, sections = [], []
    for a,b in zip(cuts, cuts[1:]):
        # A map can have a minutes-long single verse. Listen again every
        # eight bars and choose a new part only on a musical boundary.
        bounds = [a]+[v for v in song.downbeats[::8] if a+5 <= v <= b-5]+[b]
        for lo,hi in zip(bounds, bounds[1:]):
            rows = {k: track[bisect_left(starts[k], lo):bisect_left(starts[k], hi)] for k,track in tracks.items()}
            singing = sum(min(e.end,hi)-max(e.start,lo) for e in line.voices.between(lo,hi) if e.label=="Vocal")
            bias = {"Lead": 1.6 if singing > .4*(hi-lo) else .85, "Bass": 1.18, "Drums": .85}
            kind = max(rows, key=lambda k: min(len(rows[k]), 1.8*(hi-lo))*bias[k])
            sections.append((lo,hi,kind))
            for t,l,d,p,k in rows[kind]:
                if out and t-out[-1][0] < {"beginner":.48,"easy":.3,"normal":.15,"hard":.1,"expert":.09}[diff] and t>out[-1][0]:
                    continue
                out.append((t,l,min(d,max(0.,hi-t-.1)),p,k))
    return out, sections
