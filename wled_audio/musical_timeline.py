"""One immutable performance in player seconds for the game and GPU.

The model files are in capture seconds. Translate exactly once here. Sampling
is stateless so scrubbing, missed frames and two displays give the same answer.
"""
from __future__ import annotations

from bisect import bisect_left, bisect_right
from dataclasses import dataclass
import math
from pathlib import Path
import threading

import numpy as np

from . import song_data

PITCHES = "C C# D D# E F F# G G# A A# B".split()
CHANNELS = ("bassline", "chords", "keys", "drums", "voices", "instruments", "structure",
            "groove", "solos", "emotion", "stem_levels", "notes", "melody")
RATE = 25
POINTS = 48
# Five melodic parts, then low end and percussion. Match the names emitted by
# the classifier, not substrings like "bass" in "acoustic bass guitar".
PARTS = (("electric guitar", "acoustic guitar", "guitar"), ("piano", "electric piano", "accordion", "organ"),
         ("strings",), ("synthesizer", "synth"), ("saxophone", "brass", "flute"),
         ("bass",), ("drums",))
FIFTHS = tuple((math.cos(i*7*math.pi/6), math.sin(i*7*math.pi/6)) for i in range(12))


def _parts(event):
    scores = dict(event.families)
    return tuple(min(1., max(0., (max(scores.get(x, 0.) for x in group) - .08) * 1.55))
                 for group in PARTS)


@dataclass(frozen=True, slots=True)
class Event:
    start: float
    end: float
    label: str
    confidence: float
    midi: int = 0
    tones: tuple = ()
    families: tuple = ()
    levels: tuple = ()
    swing: float = .5
    energy: float = 0.
    inversion: int = 0
    quality: str = ""


class Track:
    """Lookup the latest event or any overlapping events, including chords of notes."""
    def __init__(self, events):
        self.events = tuple(sorted(events, key=lambda e: e.start))
        self.starts = tuple(e.start for e in self.events)
        self.longest = max((e.end - e.start for e in self.events), default=0.)

    def at(self, t):
        i = bisect_right(self.starts, t) - 1
        if i >= 0 and t < self.events[i].end:
            return self.events[i]
        return None

    def between(self, start, end):
        lo = bisect_left(self.starts, start - self.longest)
        hi = bisect_left(self.starts, end)
        return tuple(e for e in self.events[lo:hi] if e.end > start)

    def upcoming(self, t):
        i = bisect_right(self.starts, t)
        return self.events[i] if i < len(self.events) else None


def _events(rows, origin, end):
    for row in rows if isinstance(rows, list) else ():
        try:
            a, b = float(row["start"]) + origin, float(row["end"]) + origin
            confidence = float(row.get("confidence", 1.))
            if not (origin <= a < b and a < end and math.isfinite(b) and 0 <= confidence <= 1):
                continue
            levels = row.get("dbfs")
            yield Event(a, min(end, b), str(row.get("label", "")), confidence,
                        int(row.get("midi", 0)), tuple(PITCHES.index(x) for x in row.get("tones", ()) if x in PITCHES),
                        tuple((str(x).lower(), float(row.get("evidence", {}).get(x, confidence)))
                              for x in row.get("instruments", ())),
                        tuple(float(levels[k]) for k in song_data.STEMS) if levels else (),
                        float(row.get("swing_percent", 50)) / 100, float(row.get("energy", 0)),
                        int(row.get("inversion") or 0), str(row.get("quality","")))
        except (KeyError, TypeError, ValueError, OverflowError, AttributeError):
            continue


class Timeline:
    def __init__(self, song, data):
        self.start, self.end = song.pos0, song.end
        for name in CHANNELS:
            setattr(self, name, Track(_events(data.get(name), self.start, self.end)))
        self.sections = [(e.start, e.end, e.label) for e in self.structure.events] or song.sections
        self.bass = Track(self._bass_events())
        self.contour = self._contour()
        self.drum_accents = Track(e for e in self.drums.events
                                  if e.label in ("tom","crash","snare") and e.confidence >= .67)
        self.solo = Track(e for e in self.solos.events if e.confidence >= .35 and e.end-e.start >= 2)
        self.leads = Track(self._instrumental_leads())

    def _instrumental_leads(self):
        """A soft visual focus only. Never promote these estimates to solo tags."""
        for band in self.instruments.events:
            t = (band.start + band.end) * .5
            voice = self.voices.at(t)
            if (not voice or voice.label != "Instrumental" or voice.confidence < .5
                    or voice.end - voice.start < 2.4):
                continue
            stem = self.stem_levels.at(t)
            if stem and stem.levels:
                vocals, bass, drums, other = stem.levels
                if other < max(-46, vocals + 4, bass - 9, drums - 9):
                    continue
            parts = _parts(band)[:5]
            first, second = sorted(parts, reverse=True)[:2]
            if first < .38 or first - second < .13:
                continue
            # At most one attack per 120 ms. A block chord isn't a moving lead.
            attacks = {}
            start = max(t-1.2, voice.start)
            for n in self.notes.between(start, min(t+1.2, voice.end)):
                if n.start >= start and 55 <= n.midi <= 92 and n.confidence >= .58:
                    bucket = round(n.start / .12)
                    if bucket not in attacks or attacks[bucket].confidence < n.confidence:
                        attacks[bucket] = n
            if len(attacks) < 4 or len({n.midi for n in attacks.values()}) < 3:
                continue
            if max(n.start for n in attacks.values()) - min(n.start for n in attacks.values()) < .9:
                continue
            strength = min(.46, first * .55) * min(1., (first-second)*3)
            yield Event(max(voice.start, band.start), min(voice.end, band.end),
                        ("guitar", "keys", "strings", "synth", "winds")[parts.index(first)], strength)

    def visual_parts(self, out, t):
        """Sample the cast, circular chord coordinates, spotlight and 12 chord tones."""
        if not self.start <= t < self.end:
            return
        band = self.instruments.at(t)
        if band:
            parts = _parts(band)
            out[:5], out[6:8] = parts[:5], parts[5:]
        voice = self.voices.at(t)
        if voice and voice.label == "Vocal":
            out[5] = voice.confidence
        chord = self.chords.at(t)
        if chord and chord.tones and chord.confidence >= .3:
            # Circle neighbours move a short way, including the F / C wrap.
            weight = min(1., chord.confidence * 2.)
            x, y = FIFTHS[chord.tones[0]]
            colour = -1. if "min" in chord.quality or "dim" in chord.quality else 1.
            spread = (.35 * min(2, max(0, chord.inversion)) +
                      (.65 if len(chord.tones) > 3 else -.45 if "sus" in chord.quality else 0.))
            out[8:12] = x*weight, y*weight, colour*weight, min(1., spread)*weight
            for tone in chord.tones:
                out[16+tone] = weight
        solo = self.solo.at(t)
        focus = solo or self.leads.at(t)
        if focus:
            level = min(1., .65+solo.confidence*.5) if solo else focus.confidence
            label = focus.label.lower()
            side = 1. if "guitar" in label else -1. if "piano" in label or label == "keys" else 0.
            out[12], out[14] = level, level*side
            note = max((n for n in self.notes.between(t-.12, t+.001)
                        if n.start <= t and 55 <= n.midi <= 92 and n.confidence >= .5),
                       key=lambda n: (n.start, n.confidence), default=None)
            if note:
                out[13] = level * math.tanh((note.midi-68)/10.)
                out[15] = level * note.confidence * math.exp(-7*(t-note.start))

    @classmethod
    def load(cls, song):
        data = song_data._read(Path(song.path).with_suffix(".analysis.json"))
        if (not isinstance(data, dict) or data.get("version") != song_data.VERSION
                or not data.get("complete") or not song.meta.get("key")
                or data.get("key") != song.meta["key"] or song.meta.get("learned_at") is None
                or data.get("learned_at") != song.meta["learned_at"]):
            return None
        return cls(song, data)

    def _bass_events(self):
        for note in self.bassline.events:
            if not (24 <= note.midi <= 60 and note.confidence >= .45 and note.end - note.start >= .075):
                continue
            stem = self.stem_levels.at((note.start + note.end) * .5)
            if stem and stem.levels:
                db = stem.levels[1]
                if db < -56 or db < max(stem.levels) - 26:
                    continue
            yield note

    def _contour(self):
        # Pre-filter a continuous pitch curve and presence envelope once.
        # Normalise around this recording's register so a two-note riff still moves.
        n = math.ceil((self.end - self.start) * RATE) + 1
        curve = np.zeros((n, 2), np.float32)
        if self.bass.events:
            low, high = np.percentile([e.midi for e in self.bass.events], [12, 88])
            mid, spread = (low + high) / 2, max(2.5, (high - low) * .58)
            for e in self.bass.events:
                a, b = round((e.start-self.start)*RATE), round((e.end-self.start)*RATE)
                curve[a:b] = (math.tanh((e.midi-mid)/spread) * e.confidence, e.confidence)
            kernel = np.array([1, 3, 5, 3, 1], np.float32) / 13
            for i in range(2):
                curve[:, i] = np.convolve(curve[:, i], kernel, "full")[2:n+2]
        return curve

    def accents(self, out, t):
        """Short attacks stay crisp, slower cues are smoothed in the visualizer."""
        for e in self.drum_accents.between(t-.65, t+.001):
            i = {"snare":0, "tom":1, "crash":2}[e.label]
            strength = e.confidence * math.exp((e.start-t) * (4 if i==2 else 11))
            out[i] = max(out[i], strength)
        chord = self.chords.at(t)
        if chord and chord.confidence >= .3:
            out[3] = 1. if len(chord.tones)>=4 else -1. if "sus" in chord.quality else 0.
        key = self.keys.at(t)
        if key and key.confidence >= .45 and key.label.split(" ")[0] in PITCHES:
            out[4] = PITCHES.index(key.label.split(" ")[0])/12
        if self.solo.at(t):
            out[5] = 1.
        mood = self.emotion.at(t)
        if mood and math.isfinite(mood.energy):
            out[6] = min(1., max(-1., mood.energy))
        part = self.structure.at(t)
        if part and part.label in ("build","pre-chorus"):
            out[7] = min(1., 4./max(4.,part.end-t))

    def write(self, out, t):
        """Write two seconds of bass history and the current arrangement to GPU uniforms."""
        if not self.start <= t < self.end:
            return
        frame = (t-self.start)*RATE
        i = int(frame)
        n = min(POINTS, i + 1)
        dest = out[:2*POINTS].reshape(-1, 2)
        dest[:n] = ((1 - (frame-i))*self.contour[i-n+1:i+1] + (frame-i)*self.contour[i-n+2:i+2])[::-1]
        note = self.bass.at(t)
        chord = self.chords.at(t)
        voice = self.voices.at(t)
        part = self.structure.at(t)
        band = self.instruments.at(t)
        out[96] = 1.
        out[97] = math.exp(-10*(t-note.start))*note.confidence if note else 0.
        if chord and chord.tones and chord.confidence >= .30:
            out[98] = chord.tones[0] / 12
            out[99] = math.exp(-3*(t-chord.start)) * chord.confidence
            out[100] = -1 if "min" in chord.quality else 1
            out[101] = chord.inversion
        if voice and voice.label == "Vocal":
            out[102] = min(1., (t-voice.start)*4, (voice.end-t)*4) * voice.confidence
        if part:
            out[103] = {"intro": .18, "pre-chorus": .62, "build": .72, "chorus": .88,
                        "drop": 1., "bridge": .28, "breakdown": .15, "outro": .08}.get(part.label, .42)
        if band:
            for j, family in enumerate(("guitar", "piano", "strings", "synth")):
                strength = max((v for k, v in band.families if family in k), default=0.)
                out[104+j] = min(1., max(0., strength * 2.5))


class TimelineLoader:
    """Only decode the active song. A pre-learn can finish after playback starts."""
    def __init__(self):
        self.song = self.worker = None
        self.next_check = 0.

    def update(self, song, now):
        if song is not self.song:
            self.song, self.next_check = song, 0.
        if (song is None or getattr(song, "timeline", None) is not None or not getattr(song, "path", None)
                or now < self.next_check or (self.worker and self.worker.is_alive())):
            return
        self.next_check = now + 3.

        def load():
            try:
                # The ready file is written last. Avoid decoding partial analyses.
                if Path(song.path).with_suffix(".ready.json").is_file():
                    timeline = Timeline.load(song)
                    if timeline is not None:
                        song.timeline = timeline
            except (OSError, ValueError, TypeError, KeyError, OverflowError):
                return

        self.worker = threading.Thread(target=load, daemon=True, name="RAVE timeline")
        self.worker.start()
