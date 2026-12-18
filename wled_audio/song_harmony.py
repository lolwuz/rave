"""Offline pitch estimates from the mono mix, in seconds since capture began.

Each track contains half-open intervals. Confidence measures relative spectral
strength or template fit, not a calibrated probability. Octave doublings and
overtones can be ambiguous, and this does not identify individual instruments.
"""
from __future__ import annotations

import math

import numpy as np
from scipy.fft import rfft
from scipy.ndimage import median_filter, uniform_filter1d
from scipy.signal import resample_poly

_RATE = 8000
_HOP = 320
_STEP = _HOP / _RATE
_FFT = 4096
_MIDI = np.arange(24, 96)     # C1 to B6
_PC = "C C# D D# E F F# G G# A A# B".split()
_CHORDS = (
    ("", "major", (0, 4, 7)),
    ("m", "minor", (0, 3, 7)),
    ("dim", "diminished", (0, 3, 6)),
    ("aug", "augmented", (0, 4, 8)),
    ("sus2", "suspended 2", (0, 2, 7)),
    ("sus4", "suspended 4", (0, 5, 7)),
    ("7", "dominant 7", (0, 4, 7, 10)),
    ("maj7", "major 7", (0, 4, 7, 11)),
    ("m7", "minor 7", (0, 3, 7, 10)),
    ("m7b5", "half diminished 7", (0, 3, 6, 10)),
    ("dim7", "diminished 7", (0, 3, 6, 9)),
)


def _pitches(audio: np.ndarray, sr: int) -> np.ndarray:
    """Interpolate Hann-window spectral peaks in batches, retaining only MIDI bins."""
    gcd = math.gcd(sr, _RATE)
    samples = resample_poly(audio, _RATE // gcd, sr // gcd)
    count = (len(samples) + _HOP - 1) // _HOP
    pitches = np.zeros((count, len(_MIDI)), np.float32)
    # A longer window resolves bass, a shorter one follows melodic attacks.
    for width, low, high in ((2560, 24, 48), (1280, 48, 96)):
        window = np.hanning(width).astype(np.float32)
        window *= 2 / window.sum()
        lo = int(440 * 2 ** ((low - 70) / 12) * _FFT / _RATE)
        hi = int(440 * 2 ** ((high - 69) / 12) * _FFT / _RATE)
        for i in range(0, count, 256):
            batch = pitches[i:i + 256]
            start = i * _HOP + _HOP // 2 - width // 2
            end = start + (len(batch) - 1) * _HOP + width
            block = np.pad(samples[max(0, start):end], (max(0, -start), max(0, end - len(samples))))
            frames = np.lib.stride_tricks.sliding_window_view(block, width)[::_HOP]
            spec = np.abs(rfft(frames * window, _FFT))
            band = spec[:, lo:hi]
            factor = 2.8 if low == 24 else 3.5
            floor = np.maximum(0.00015, factor * band.mean(axis=1, keepdims=True))
            row, col = np.nonzero((band > floor) & (band > spec[:, lo - 1:hi - 1])
                                  & (band >= spec[:, lo + 1:hi + 1]))
            col += lo
            left, peak, right = (spec[row, col + offset] for offset in (-1, 0, 1))
            delta = .5 * (right - left) / (2 * peak - left - right + 1e-12)
            midi = np.rint(69 + 12 * np.log2((col + delta) * _RATE / (_FFT * 440))).astype(int)
            keep = (midi >= low) & (midi < high)
            np.maximum.at(batch, (row[keep], midi[keep] - _MIDI[0]), peak[keep])

    # Discount peaks explainable by a lower fundamental. An independently
    # strong octave still survives. Never infer a pitch solely from partials.
    residual = pitches.copy()
    for harmonic in range(2, 10):
        offset = round(12 * math.log2(harmonic))
        residual[:, offset:] -= (1.15 / harmonic) * pitches[:, :-offset]
    reference = np.maximum(pitches.max(axis=1, keepdims=True), .0005)
    strength = median_filter(residual / reference, size=(3, 1))
    threshold = np.maximum(.11, np.partition(strength, -8, axis=1)[:, -8, None])
    strength[strength < threshold] = 0
    # A window can overlap a note even when the central hop is silent.
    level = np.add.reduceat(np.abs(samples), np.arange(0, len(samples), _HOP)) / _HOP
    strength[(level < .10 * reference[:, 0]) | (reference[:, 0] < .22 * level)] = 0
    return np.sqrt(strength)


def _runs(values):
    edges = np.flatnonzero(np.diff(values)) + 1
    for a, b in zip(np.r_[0, edges], np.r_[edges, len(values)]):
        yield int(a), int(b), int(values[a])


def _event(a, b, step, duration, label, confidence, **fields):
    return dict(start=round(a * step, 4), end=min(duration, round(b * step, 4)),
                label=label, confidence=round(float(np.clip(confidence, 0, 1)), 3), **fields)


def _note(a, b, index, pitches, duration):
    midi = int(_MIDI[index])
    return _event(a, b, _STEP, duration, f"{_PC[midi % 12]}{midi // 12 - 1}",
                  pitches[a:b, index].mean(), midi=midi, hz=round(440 * 2 ** ((midi - 69) / 12), 2))


def _notes(pitches, duration):
    notes = []
    for index, voice in enumerate(pitches.T):
        for a, b, active in _runs(voice > 0):
            if active and b - a >= 3:
                notes.append(_note(a, b, index, pitches, duration))
            elif active:
                voice[a:b] = 0  # suppress transient peaks in the other tracks too
    notes.sort(key=lambda e: (e["start"], e["midi"]))

    # Track one dominant low voice, preferring the lower note on close ties.
    low = pitches[:, _MIDI <= 55]
    scores = low * np.linspace(1.25, .75, low.shape[1])
    voice = scores.argmax(axis=1)
    voice[scores.max(axis=1) == 0] = -1
    bass = [_note(a, b, index, pitches, duration)
            for a, b, index in _runs(voice) if index >= 0 and b - a >= 3]
    return notes, bass


def _stable_path(fit, penalty):
    """Best sequence with a fixed cost per change, linear in the number of labels."""
    scores = fit.copy()
    back = np.zeros_like(scores, dtype=int)
    indices = np.arange(scores.shape[1])
    for i in range(1, len(fit)):
        prev = scores[i - 1]
        switch = prev.max() - penalty
        back[i] = np.where(prev >= switch, indices, prev.argmax())
        scores[i] += np.maximum(prev, switch)
    path = np.empty(len(scores), dtype=int)
    path[-1] = scores[-1].argmax()
    for i in range(len(path) - 1, 0, -1):
        path[i - 1] = back[i, path[i]]
    return path


def _chords(pitches, duration):
    # Pool into 200 ms intervals. Max across octaves stops a doubled note
    # overwhelming the other chord tones.
    pooled = np.add.reduceat(pitches, np.arange(0, len(pitches), 5), axis=0)
    pooled /= np.maximum(pooled.max(axis=1, keepdims=True), 1e-6)
    chroma = pooled.reshape(len(pooled), -1, 12).max(axis=1)
    active = chroma.max(axis=1) > 0
    # Combine staggered chord tones over 600 ms. Never extend across silence.
    smooth = uniform_filter1d(chroma, 3, axis=0, mode="nearest")
    smooth /= np.maximum(smooth.max(axis=1, keepdims=True), 1e-6)
    present = smooth >= .25
    low = (pooled >= .45).argmax(axis=1) % 12
    votes = np.eye(12)[low] * active[:, None]
    bass = uniform_filter1d(votes, 3, axis=0, mode="nearest").argmax(axis=1)
    templates = np.zeros((12 * len(_CHORDS), 12), np.float32)
    for i, template in enumerate(templates):
        for interval in _CHORDS[i // 12][2]:
            template[(i + interval) % 12] = 1
    size = templates.sum(axis=1)
    normalized = smooth / np.maximum(np.linalg.norm(smooth, axis=1, keepdims=True), 1e-6)
    fit = normalized @ templates.T / np.sqrt(size)
    score = fit - .12 * (size - present.astype(np.float32) @ templates.T)
    score -= .04 * (size - 3)
    score += .055 * (bass[:, None] == np.arange(len(templates)) % 12)
    score[~active] = 0
    # An explicit unknown state lets isolated or conflicting pitches abstain.
    best = _stable_path(np.column_stack((score, np.full(len(score), .76))), .15)
    best[(best == len(templates)) | ~active] = -1
    events = []
    for a, b, chord in _runs(best):
        if chord < 0 or b - a < 2:
            continue
        if not np.all(present[a:b, templates[chord] > 0].any(axis=0)):
            continue
        kind, root = divmod(chord, 12)
        suffix, quality, intervals = _CHORDS[kind]
        tones = [_PC[(root + n) % 12] for n in intervals]
        # A passing bass note shouldn't erase a sustained chord. Split only
        # when the next inversion persists for at least two intervals.
        changes = [(i, note) for i, j, note in _runs(bass[a:b]) if j - i >= 2]
        if not changes:
            changes = [(0, int(votes[a:b].sum(axis=0).argmax()))]
        start, low = a, changes[0][1]
        for i, note in changes[1:] + [(b - a, -1)]:
            if note == low:
                continue
            inversion = tones.index(_PC[low]) if _PC[low] in tones else -1
            label = _PC[root] + suffix + ("/" + _PC[low] if low != root else "")
            events.append(_event(start, a+i, 5 * _STEP, duration, label, fit[start:a+i, chord].mean(),
                                 root=_PC[root], quality=quality, tones=tones, bass=_PC[low],
                                 inversion=inversion))
            start, low = a+i, note
    return events, chroma


def _keys(chroma, duration, bpm, chords):
    # Pearson correlation with the Krumhansl-Kessler major and minor profiles.
    major = [6.35, 2.23, 3.48, 2.33, 4.38, 4.09, 2.52, 5.19, 2.39, 3.66, 2.29, 2.88]
    minor = [6.33, 2.68, 3.52, 5.38, 2.60, 3.53, 2.54, 4.75, 3.98, 2.69, 3.34, 3.17]
    profiles = np.array([np.roll(p, n) for p in (major, minor) for n in range(12)])
    window = round(np.clip(16 * 60 / bpm, 6, 12)) if bpm > 0 else 8
    local = uniform_filter1d(chroma, window * 5, axis=0, mode="constant")[::5]
    for matrix in (profiles, local):
        matrix -= matrix.mean(axis=1, keepdims=True)
        matrix /= np.maximum(np.linalg.norm(matrix, axis=1, keepdims=True), 1e-6)
    fit = local @ profiles.T
    active = np.add.reduceat(chroma, np.arange(0, len(chroma), 5), axis=0).max(axis=1) > 0
    # Prefer the same key across neighbouring chords. A modulation must
    # accumulate enough evidence to outweigh a change of state.
    # A loud root and fifth can fit both profiles well. Let the third and
    # seventh help distinguish the modes, retaining the original correlation
    # as the reported fit. The seventh gets less weight (e.g. harmonic minor).
    # In sparse recordings a lead or a bass overtone can supply the only
    # apparent third. Require chord evidence before emphasizing these tones.
    scores = fit
    if sum(c["end"] - c["start"] for c in chords) >= .1 * duration:
        thirds = np.roll(local, -3, axis=1) - np.roll(local, -4, axis=1)
        sevenths = np.roll(local, -10, axis=1) - np.roll(local, -11, axis=1)
        mode = .2 * thirds + .16 * sevenths
        scores = fit + np.column_stack((-mode, mode))
    path = _stable_path(scores, 1.8)
    events = []
    for a, b, key in _runs(np.where(active, path, -1)):
        if key < 0 or b - a < 2 or (chroma[a * 5:b * 5].max(axis=0) > .3).sum() < 3:
            continue
        root, mode = _PC[key % 12], "major" if key < 12 else "minor"
        confidence = fit[a:b, key].mean()
        if confidence > .35:
            events.append(_event(a, b, 1., duration, f"{root} {mode}", confidence, root=root, mode=mode))
    return events


def analyze(audio: np.ndarray, sr: int, meta: dict, arrays: dict) -> dict:
    """Return JSON-native interval tracks relative to audio, excluding pos0."""
    if sr <= 0 or len(audio) < .12 * sr or not np.any(audio):
        return dict(chords=[], notes=[], bassline=[], keys=[])
    duration = len(audio) / sr
    pitches = _pitches(audio, sr)
    notes, bass = _notes(pitches, duration)
    chords, chroma = _chords(pitches, duration)
    keys = _keys(chroma, duration, meta.get("bpm", 0), chords)
    return dict(chords=chords, notes=notes, bassline=bass, keys=keys)
