"""Offline percussion, beat subdivisions, arrangement and mood since capture.

Drum types and section functions are estimates from the mix. Confidence is
relative evidence, not a probability. Energy and valence use genre.py's -1..1
scale. The acoustic fallback measures dynamics and brightness only.
"""
from __future__ import annotations

import logging

import numpy as np
from scipy.fft import rfft
from scipy.ndimage import median_filter
from scipy.signal import find_peaks, resample_poly

from .discogs import DiscogsModel, MOOD_KEYS, MoodHeads
from .genre import mood_energy, mood_valence, mood_words

_RATE = 16000
_FPS = 100
_HOP = _RATE // _FPS


def _levels(wav):
    """Amplitude in kick, tom, mid, snare wire and cymbal bands at 10 ms."""
    width = 640
    win = np.hanning(width).astype(np.float32)
    frames = np.lib.stride_tricks.sliding_window_view(
        np.pad(wav, (width // 2, width // 2 - 1)), width)[::_HOP]
    levels = np.empty((len(frames), 5), np.float32)
    for i in range(0, len(frames), 512):
        power = np.abs(rfft(frames[i:i + 512] * win, 1024)) ** 2
        # 31, 109, 328, 1500 and 4500 Hz at 15.625 Hz/bin.
        levels[i:i + len(power)] = np.sqrt(np.add.reduceat(power, [2, 7, 21, 96, 288], axis=1))
    return levels / np.sqrt(512 * np.sum(win ** 2))


def _drums(levels, duration):
    # Detect independent low and high attacks so a crash can coincide with a kick.
    rise = np.maximum(0, levels - np.pad(levels, ((2, 0), (0, 0)))[:-2])
    low, body, mid, wire, air = rise.T
    hits = []
    for cymbal, flux in ((False, low + body + .4 * mid + .6 * wire), (True, air)):
        floor = max(.0004, float(np.percentile(flux, 99)) * .07)
        local = median_filter(flux, 51, mode="reflect")
        peaks = find_peaks(np.r_[0, flux, 0], height=np.r_[0, 3 * local + floor, 0], distance=6)[0] - 1
        if not len(peaks):
            continue
        scale = max(floor, float(np.percentile(flux[peaks], 90)))
        for i in peaks:
            i = int(i)
            strength = float(flux[i] / scale)
            bass, tom, middle, snap, top = rise[max(i-1, 0):i+2].max(axis=0)
            band = 4 if cymbal else int(np.argmax((bass, tom, 0, snap)))
            attack = float(levels[i:i+4, band].max())
            before = float(levels[max(0, i-6):i, band].min()) if i >= 2 else 0.
            if attack < .0005 or before > .72 * attack:
                continue
            tail = levels[i+5:i+61, band]
            decay = (tail - before) / max(.0001, attack - before)
            if cymbal:
                # Another hi-hat inside the decay window can raise the median.
                # Look for sustained energy between attacks and a clear accent.
                long = (len(decay) >= 24 and strength >= .7
                        and np.percentile(decay[:24], 20) > .23
                        and np.median(decay[10:24]) < .9)
                if top < 1.15 * snap and not (long and top > .65 * snap):
                    continue
                label = "crash" if long else "hi-hat"
            elif bass > tom and bass > .65 * (middle + snap):
                label = "kick"
            elif tom > 1.25 * (middle + snap) and len(decay) >= 6 and .07 < np.mean(decay[:6]) < .87:
                label = "tom"
            elif snap > .35 * max(bass, tom, middle) and top < 1.15 * snap:
                label, band = "snare", 3
            else:
                continue
            start = i / _FPS
            quiet = np.flatnonzero(levels[i+4:i+81, band] < .24 * levels[i:i+4, band].max())
            length = (4 + int(quiet[0])) / _FPS if len(quiet) else .8
            hits.append(dict(start=start, end=min(duration, start + length), label=label,
                             strength=round(strength, 3),
                             confidence=round(min(.9, .3 + .5 * strength), 3)))
    return sorted(hits, key=lambda h: h["start"])


def _groove(hits, beats, meter, duration):
    """Compare offbeats with each actual beat interval, including tempo changes."""
    beats = np.unique(np.asarray(beats, float))
    beats = beats[(beats >= 0) & (beats <= duration)]
    if len(beats) < 4 or not hits:
        return []
    period = float(np.median(np.diff(beats)))
    if beats[-1] < duration:
        beats = np.append(beats, min(beats[-1] + period, duration))
    t = np.array([hit["start"] for hit in hits])
    # A kick plus a cymbal at the same instant is one subdivision.
    t = t[np.r_[True, np.diff(t) > .035]]
    out = []
    step = 4 * meter
    for i in range(0, len(beats)-1, step):
        grid = beats[i:i+step+1]
        a, b = map(float, (grid[0], grid[-1]))
        events = t[(t >= a) & (t < b)]
        if len(events) < 4:
            continue
        phase = np.interp(events, grid, np.arange(len(grid))) % 1
        on = (phase < .1) | (phase > .9)
        # Correct a small systematic offset between beat tracker and attacks.
        bias = float(np.median((phase[on] + .5) % 1 - .5)) if on.any() else 0.
        phase = (phase - bias) % 1
        off = phase[(phase >= .39) & (phase <= .72)]
        # A regular middle hit in both halves of a beat is sixteenth-note
        # subdivision. Test these shorter pairs independently of the eighths.
        early = phase[(phase >= .19) & (phase <= .36)]
        late = phase[(phase >= .69) & (phase <= .86)]
        subdivision = "eighth"
        if min(len(early), len(late)) >= max(3, .45 * len(off)):
            off = 2 * np.r_[early, late - .5]
            subdivision = "sixteenth"
        ratio = float(np.median(off)) if len(off) >= 3 else None
        confidence = 0.
        label = "Unclear subdivision"
        if ratio is not None:
            confidence = float(np.mean(np.abs(off - ratio) < .055) * min(1., len(off) / 6))
            if confidence >= .45:
                if subdivision == "eighth" and ratio >= .61 and len(early) >= .65 * len(off):
                    label = "Triplets"
                else:
                    label = "Swing" if ratio >= .565 else "Straight" if ratio >= .44 else "Early offbeat"
        out.append(dict(start=a, end=b, label=label, confidence=round(confidence, 3),
                        swing_percent=None if ratio is None or label == "Triplets" else round(100 * ratio, 1),
                        subdivision=subdivision if ratio is not None else "unknown",
                        offbeat_fraction=round(1 - float(on.mean()), 3),
                        hits_per_beat=round(len(events) / (len(grid)-1), 2),
                        bpm=round(60 / float(np.median(np.diff(grid))), 1)))
    return out


def _structure(meta, arrays, duration):
    """Refine the saved map while preserving its underlying lighting cues."""
    sections = meta.get("sections", [])
    moves = meta.get("movements", [])
    intensity = np.asarray(arrays.get("inten", []), float) / 255
    bar = 60 * (meta.get("beats_per_bar") or 4) / (meta.get("bpm") or 120)
    full_end = duration + meta.get("pos0", 0) >= (meta.get("duration") or 0) - 2
    peaks = {"chorus", "drop"}
    out = []

    def level(a, b):
        values = intensity[round(a * _FPS):round(b * _FPS)]
        return float(values.mean()) if len(values) else 0.

    def add(a, b, label, role, confidence):
        if b > a:
            out.append(dict(start=a, end=b, label=label, map_role=role, confidence=confidence))

    for i, (start, end, role) in enumerate(sections):
        a, b = max(0., float(start)), min(duration, float(end))
        prev = sections[i-1][2] if i else ""
        following = sections[i+1][2] if i+1 < len(sections) else ""
        unique = any(a <= t < b and sum(m[2] == group for m in moves) == 1
                     for t, _, group, _ in moves)
        if (full_end and not following and prev in peaks and role in ("verse", "breakdown")
                and (b-a <= 8 * bar or level(a, b) < .35)):
            add(a, b, "outro", role, .65)
        elif (prev in peaks and following in peaks and a >= .48 * duration
              and (role == "breakdown" or (role == "verse" and unique))):
            add(a, b, "bridge", role, .55)
        elif following == "chorus" and role in ("build", "breakdown") and b-a <= 8 * bar:
            add(a, b, "pre-chorus", role, .6)
        elif role == "verse" and following == "chorus" and b-a >= 6 * bar:
            # A rise confined to the last few bars can share the verse's map role.
            split = b - min(4, int((b-a) / (2 * bar))) * bar
            lines = np.asarray(arrays.get("downbeats", []))
            near = lines[np.abs(lines - split) <= .5 * bar]
            if len(near):
                split = float(near[np.argmin(np.abs(near - split))])
            if level(split, b) - level(a, split) > .15:
                add(a, split, role, role, .65)
                add(split, b, "pre-chorus", role, .55)
            else:
                add(a, b, role, role, .65)
        else:
            add(a, b, role, role, .65)
    return out


def _emotion(wav, levels, duration):
    model = DiscogsModel("effnet")
    try:
        if model.present() and MoodHeads().present():
            model.load()
        if model.moods is None:
            model = None
    except Exception:
        logging.debug("Offline mood model unavailable", exc_info=True)
        model = None
    out = []
    reference = max(.0001, float(np.percentile(np.linalg.norm(levels, axis=1), 95)))
    for a in range(0, len(wav), 6 * _RATE):
        clip = wav[a:a + 6 * _RATE]
        rms = float(np.sqrt(np.mean(clip ** 2)))
        if rms < .0001:
            continue
        row = dict(start=a / _RATE, end=min(duration, (a + len(clip)) / _RATE))
        moods = {}
        if model is not None and len(clip) >= 2 * _RATE:
            try:
                scores = model.predict(clip)[len(model.labels):]
                if len(scores) == len(MOOD_KEYS) and np.isfinite(scores).all():
                    moods = {k: round(float(v), 4) for k, v in zip(MOOD_KEYS, scores)}
            except Exception:
                logging.debug("Offline mood inference failed", exc_info=True)
                model = None
        if moods:
            energy, valence = mood_energy(moods), mood_valence(moods)
            row.update(method="discogs-effnet")
        else:
            chunk = levels[a // _HOP:(a + len(clip) + _HOP - 1) // _HOP]
            bright = float(chunk[:, 3:].sum() / max(1e-8, chunk.sum()))
            energy = float(np.clip(1 + 20 * np.log10(rms / reference) / 12, -1, 1))
            valence = bright - .35
            row.update(method="loudness/brightness proxy")
        activity = "Energetic" if energy > .2 else "Calm" if energy < -.2 else "Moderate"
        tone = "bright" if valence > .15 else "dark" if valence < -.15 else "neutral"
        row.update(label=mood_words(moods) or f"{activity} · {tone}",
                   energy=round(energy, 3), valence=round(valence, 3))
        if moods:
            row["moods"] = moods
        out.append(row)
    return out


def percussion(audio, sr, meta, arrays, active=None):
    """Re-estimate percussion from an isolated drum track when available."""
    duration = len(audio) / sr
    wav = resample_poly(audio, _RATE, sr) if sr != _RATE else audio
    drums = _drums(_levels(wav), duration)
    if active is not None:
        drums = [d for d in drums if active[int(d["start"])]]
    groove = _groove(drums, arrays.get("beats", []), meta.get("beats_per_bar") or 4, duration)
    return dict(drums=drums, groove=groove)


def analyze(audio, sr, meta, arrays):
    duration = len(audio) / sr
    if not len(audio) or not np.any(audio):
        return dict(drums=[], groove=[], structure=[], emotion=[])
    wav = resample_poly(audio, _RATE, sr) if sr != _RATE else audio
    levels = _levels(wav)
    drums = _drums(levels, duration)
    groove = _groove(drums, arrays.get("beats", []), meta.get("beats_per_bar") or 4, duration)
    return dict(drums=drums, groove=groove, structure=_structure(meta, arrays, duration),
                emotion=_emotion(wav, levels, duration))
