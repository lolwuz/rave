"""Estimate one playable pitch line per separated lead source, in capture seconds."""
from __future__ import annotations

import math

import numpy as np
from scipy.fft import rfft
from scipy.ndimage import uniform_filter1d
from scipy.signal import resample_poly, find_peaks

from .song_harmony import _runs

_RATE = 8000
_FPS = 100
_HOP = _RATE // _FPS
_FFT = 2048
_MIDI = np.arange(40, 92)  # E2 through B6, plus a separate unvoiced state
_MIN_FRAMES = 9


def _level(wave, sr):
    """RMS in non-overlapping frames, including a partial final frame."""
    starts = np.arange(math.ceil(len(wave) * _FPS / sr)) * sr // _FPS
    power = np.add.reduceat(np.square(wave, dtype=np.float32), starts)
    return np.sqrt(power / np.diff(np.r_[starts, len(wave)])).astype(np.float32)


def _peaks(wave, sr, frames):
    """Interpolate spectral peaks on the pitch grid, in 10 ms frames."""
    gcd = math.gcd(sr, _RATE)
    samples = resample_poly(np.asarray(wave, np.float32), _RATE // gcd, sr // gcd)
    width = 10 * _HOP
    window = np.hanning(width).astype(np.float32)
    window *= 2 / window.sum()
    padded = np.pad(samples, (width // 2 - _HOP // 2, width // 2 + _HOP // 2))
    blocks = np.lib.stride_tricks.sliding_window_view(padded, width)[::_HOP]
    # Keep bins above the playable range for harmonic support.
    peaks = np.zeros((frames, 108 - _MIDI[0]), np.float32)
    for i in range(0, frames, 256):
        batch = peaks[i:i+256]
        spec = np.abs(rfft(blocks[i:i+len(batch)] * window, _FFT))
        centre = spec[:, 1:-1]
        floor = np.maximum(.0002, 4 * centre.mean(axis=1, keepdims=True))
        row, col = np.nonzero((centre >= spec[:, :-2]) & (centre > spec[:, 2:]) & (centre > floor))
        col += 1
        left, top, right = (spec[row, col + offset] for offset in (-1, 0, 1))
        delta = .5 * (right - left) / (2 * top - left - right + 1e-12)
        midi = 69 + 12 * np.log2((col + delta) * _RATE / (_FFT * 440))
        # Share detuned notes across the two nearest bins. This lets the
        # path stay on one pitch through a singer's vibrato.
        index = np.floor(midi).astype(int) - _MIDI[0]
        fraction = midi - np.floor(midi)
        for j, weight in ((index, 1 - fraction), (index + 1, fraction)):
            ok = (j >= 0) & (j < peaks.shape[1])
            np.maximum.at(batch, (row[ok], j[ok]), top[ok] * weight[ok])

    return peaks


def _energy(peaks):
    return peaks[:, :len(_MIDI)] + .55 * peaks[:, 12:12 + len(_MIDI)]


def _salience(wave, sr, frames, instrumental):
    """Pool spectral peaks belonging to a single fundamental. A singer's
    second or third harmonic can easily be louder than their first.
    """
    peaks = _peaks(wave, sr, frames)
    # Keep the measured attack envelope before backing suppression.
    energy = _energy(peaks)
    if instrumental:
        # Discount stationary chord tones before pooling. A bright new
        # attack should not be attributed to an octave already ringing.
        bed = uniform_filter1d(peaks, 121, axis=0, mode="reflect")
        peaks -= .73 * np.minimum(peaks, bed)
    scores = peaks.copy()
    for offset, weight in ((12, .8), (19, .65), (24, .38), (28, .25)):
        support = peaks[:, offset:]
        if instrumental:
            support = np.minimum(support, peaks[:, :-offset])
        scores[:, :-offset] += weight * support
        scores[:, offset:] -= .4 * peaks[:, :-offset]
    strongest = peaks.max(axis=1, keepdims=True)
    weak = peaks < (.09 if instrumental else .035) * strongest
    if not instrumental:
        # A separated voice can lose its fundamental. Require both odd and
        # even partials to infer it, so a lone high note keeps its octave.
        n = peaks.shape[1] - 28
        even = peaks[:, 12:12+n] + peaks[:, 24:24+n]
        odd = peaks[:, 19:19+n] + peaks[:, 28:28+n]
        weak[:, :n] &= np.minimum(even, odd) < .15 * strongest
        # Agreement of the first three partials is particularly strong
        # evidence, even when the second one is far louder than the root.
        scores[:, :-19] += 1.4 * np.minimum.reduce([peaks[:, :-19], peaks[:, 12:-7], peaks[:, 19:]])
    scores[weak] = 0.
    return np.maximum(scores[:, :len(_MIDI)], 0.), energy


def _register(salience, active, level):
    """Resolve competing pitches using the register of the surrounding phrase."""
    strongest = salience.max(axis=1)
    # Count nearby strong pitches within a fifth over a moving 6.5 seconds.
    prior = np.zeros_like(salience)
    prior[np.arange(len(salience)), salience.argmax(axis=1)] = active & (strongest > .5 * level)
    prior = uniform_filter1d(prior, 651, axis=0)
    prior = uniform_filter1d(prior, 15, axis=1, mode="constant")
    prior /= np.maximum(.00001, prior.max(axis=1, keepdims=True))
    # Keep genuine leaps when a single clear pitch dominates.
    ambiguous = salience.sum(axis=1) > 1.6 * strongest
    salience[ambiguous] *= .35 + .65 * prior[ambiguous]


def _path(scores, attacks):
    """Find a single pitch path through chords. Prefer nearby pitches
    within a phrase and allow a fresh start in any register after a rest.
    """
    fit = np.column_stack((scores, np.full(len(scores), .36, np.float32)))
    cost = np.full((fit.shape[1], fit.shape[1]), 1.4, np.float32)
    distance = np.abs(_MIDI[:, None] - _MIDI)
    # A single semitone can also be the edge of a wide vibrato.
    cost[:-1, :-1] = 2. + .11 * np.minimum(16, distance) + .65 * (distance == 1)
    np.fill_diagonal(cost, 0.)
    # An audible attack is a better place to change pitch than a bend
    # a few frames earlier or later in the same syllable.
    attack_cost = .1 * cost
    back = np.empty_like(fit, dtype=np.int16)
    indices = np.arange(fit.shape[1])
    for i in range(1, len(fit)):
        choices = fit[i-1] - (attack_cost if attacks[i] else cost)
        back[i] = choices.argmax(axis=1)
        fit[i] += choices[indices, back[i]]
    path = np.empty(len(fit), dtype=int)
    path[-1] = fit[-1].argmax()
    for i in range(len(path)-1, 0, -1):
        path[i-1] = back[i, path[i]]
    return path


def _vibrato(path, scores, attacks):
    """Treat continuous oscillation through one centre pitch as a sustain."""
    runs = [(a, b, j) for a, b, j in _runs(path) if j < len(_MIDI)]
    i = 0
    while i + 3 < len(runs):
        a, b, j = runs[i]
        other = runs[i+1][2]
        centre = (j + other) // 2
        if abs(j-other) != 2 or not 5 <= b-a <= 15:
            i += 1
            continue
        k = i + 1
        while k < len(runs):
            left, right, pitch = runs[k]
            if ((k > i+1 and pitch != runs[k-2][2]) or left-b > 2 or not 5 <= right-left <= 15
                    or attacks[b-2:left+3].any() or scores[b-1:left+1, centre].max() < .5):
                break
            b = right
            k += 1
        if k - i >= 4:
            path[a:b] = centre
            scores[a:b, centre] = scores[a:b, centre-1:centre+2].max(axis=1)
            i = k
        else:
            i += 1


def _glide(path, energy, a, b, j):
    """A continuous slide crosses a semitone without settling on it."""
    if a == 0 or b == len(path) or b-a > 20 or not 0 < j < len(_MIDI)-1:
        return False
    before, after = path[a-1], path[b]
    if before >= len(_MIDI) or after >= len(_MIDI) or (before-j) * (after-j) >= 0:
        return False
    bands = energy[a:b, j-1:j+2]
    contour = (bands[:, 2] - bands[:, 0]) / (bands.sum(axis=1) + .0001)
    motion = np.diff(contour) * np.sign(after - before)
    return abs(contour[-1] - contour[0]) > .5 and (motion > .025).mean() > .78


def _rearticulated(energy, i, j):
    """Verify an instrumental repeat before backing suppression exaggerates
    small swells in a sustained chord. A gentler pluck needs a matching
    attack in its second harmonic.
    """
    def strength(pitch):
        band = energy[i-5:i+5, max(0, pitch-1):pitch+2]
        return band[:4].sum(), band[-4:].sum()

    before, after = strength(j)
    if after > 2 * before:
        return True
    octave_before, octave_after = strength(j+12)
    return after > 1.3 * before and octave_after > max(.15 * after, 1.3 * octave_before)


def _strikes(level, salience, attacks, a, b, j, energy=None):
    """Split repeated strikes by local gain in the sounding pitch band."""
    if b - a < 2 * _MIN_FRAMES:
        return [a, b]
    # Pool the neighbours to keep vibrato from looking like a fresh attack.
    band = salience[a:b, max(0, j-1):j+2].sum(axis=1)
    rms = level[a:b]
    power = uniform_filter1d(band, 3)
    loud = uniform_filter1d(rms, 3)
    rise = np.zeros(b-a)
    rise[3:-2] = (loud[5:] - loud[:-5]) * np.maximum(0., power[5:] - power[:-5])
    # Pick the centre of a rise, then use an actual short breath when
    # present. A dip shorter than the pitch window can still be audible.
    for i in np.flatnonzero(attacks[a:b]):
        if 0 < i < len(rms) - 3 and rms[i-1] < rms[i]:
            rise[i] = max(rise[i], loud[i+2] * power[i+2])
    rise[:_MIN_FRAMES] = rise[b-a-_MIN_FRAMES+1:] = 0.
    cuts = [a]
    for i in find_peaks(rise, distance=_MIN_FRAMES)[0]:
        if attacks[a+i] or (loud[i+2] > 1.35 * loud[i-3] and power[i+2] > 1.3 * power[i-3]):
            if energy is not None and not attacks[a+i] and not _rearticulated(energy, a+i, j):
                continue
            # A local minimum immediately before the rise marks the release.
            valley = int(np.argmin(rms[i-3:i+1])) + i-3
            if rms[valley] < .8 * rms[i] and rms[valley] < .85 * rms[i-7:i-3].mean():
                i = valley+1
            if a+i-cuts[-1] >= _MIN_FRAMES:
                cuts.append(int(a+i))
    return cuts + [b]


def _onset(level, salience, a, b, j):
    """Find the centre of the attack on this pitch, including when a
    preceding note still dominates the pitch path for a few frames."""
    if a < 4 or level[a-1] == 0 or level[a] > 2. * level[a-1]:
        return a
    lo, hi = max(0, a-10), min(b, a+8)
    band = uniform_filter1d(salience[lo:hi, j], 3)
    # Index i compares 30 ms averages centred 25 ms before and after i.
    gain = band[5:] - band[:-5]
    candidates = np.arange(len(gain)) + lo + 3
    k = int(np.argmax(gain * (1. - .05 * abs(candidates - a))))
    if gain[k] <= .45 * band.max() or band[k+5] < 2 * band[k]:
        return a
    # For a gradual swell, favour the leading edge of the rise.
    i = int(candidates[k])
    while i > lo + 1 and band[i-lo-1] > band[k] + .38 * gain[k]:
        i -= 1
    if i < a and level[i] < .15 * level[a]:
        return a
    return i if b-i >= _MIN_FRAMES else a


def _line(wave, sr, label, level, floor):
    active = level >= floor
    if not active.any():
        return
    instrumental = label == "instrumental"
    salience, energy = _salience(wave, sr, len(level), instrumental)
    if instrumental:
        salience *= np.interp(_MIDI, [40, 65], [.65, 1.])
    else:
        salience *= np.interp(_MIDI, [65, 72, 84, 85], [1., .8, .55, 0.])
    _register(salience, active, level)
    # A weak, diffuse spectrum (breaths, percussion leakage) may abstain.
    reference = np.maximum(salience.max(axis=1), uniform_filter1d(level, 7) * (.55 if instrumental else .95))
    scores = salience / np.maximum(.0001, reference[:, None])
    scores[~active] = 0.
    attacks = np.zeros(len(level), dtype=bool)
    attacks[1:-2] = uniform_filter1d(level, 3)[3:] > 2.6 * level[:-3]
    path = _path(scores, attacks)
    path[~active] = len(_MIDI)
    _vibrato(path, scores, attacks)
    # Keep a brief scoop or pitch tail at the edge of a held note.
    for a, b, j in _runs(path):
        if j == len(_MIDI) or b-a >= _MIN_FRAMES:
            continue
        if (b < len(path) and (a == 0 or not active[a-1]) and path[b] < len(_MIDI)
                and abs(path[b]-j) == 1 and not attacks[b-1:b+2].any()):
            path[a:b] = path[b]
        elif (a and (b == len(path) or not active[b]) and path[a-1] < len(_MIDI)
              and abs(path[a-1]-j) == 1 and not attacks[a-1:a+2].any()):
            path[a:b] = path[a-1]
    previous = None
    for a, b, j in _runs(path):
        if j == len(_MIDI) or b - a < _MIN_FRAMES or _glide(path, energy, a, b, j):
            continue
        cuts = _strikes(level, salience, attacks, a, b, j, energy if instrumental else None)
        for start, end in zip(cuts, cuts[1:]):
            confidence = float(np.mean(scores[start:end, j]))
            if confidence >= .5:
                if start == a and not attacks[max(0, a-1):a+2].any():
                    start = _onset(level, energy, start, end, j)
                if previous is not None:
                    start = max(start, round(previous["start"] * _FPS) + _MIN_FRAMES)
                    previous["end"] = min(previous["end"], start / _FPS)
                    yield previous
                previous = dict(start=start / _FPS, end=min(end / _FPS, len(wave) / sr),
                                midi=int(_MIDI[j]), confidence=round(confidence, 3), label=label)
    if previous is not None:
        yield previous


def _audible_attacks(events, energy):
    """Check stem onsets against the pitch as heard in the full recording.

    A stem can bleed in before its note breaks through the backing.
    Look for a distinct gain of the same pitch or its octave within 60 ms.
    Keep the isolated source timing for legato changes and buried notes.
    """
    smooth = uniform_filter1d(energy, 3, axis=0)
    previous = {}
    for e in events:
        j = e["midi"] - _MIDI[0]
        a, b = round(e["start"] * _FPS), round(e["end"] * _FPS)
        prev = previous.get(e["label"])
        previous[e["label"]] = e
        lo = max(3, a-6)
        if prev is not None:
            lo = max(lo, round(prev["start"] * _FPS) + _MIN_FRAMES)
        hi = min(a+6, b-_MIN_FRAMES)
        if hi <= lo:
            continue
        before = smooth[lo-3:hi-2, j]
        after = smooth[lo+2:hi+3, j]
        delta = np.arange(lo, hi+1) - a
        gain = (after-before) * (1.-.065*abs(delta))
        k = gain.argmax()
        if gain[k] < .001 or after[k] < 2 * before[k] or after[k] < .12 * smooth[lo:hi+3].max():
            continue
        e["start"] = (lo + int(k)) / _FPS
        if prev is not None:
            prev["end"] = min(prev["end"], e["start"])


def extract(parts, sr):
    """Trace the vocals and backing independently on equal-length mono stems.

    Other sources contribute to audibility and onset checks only.
    Confidence measures relative spectral support for the chosen pitch.
    """
    if sr < _FPS or not parts or len(next(iter(parts.values()))) * _FPS < _MIN_FRAMES * sr:
        return []
    levels = {name: _level(wave, sr) for name, wave in parts.items()}
    loudest = np.maximum.reduce(list(levels.values()))
    floor = np.maximum(.001, .1 * uniform_filter1d(loudest, 15, mode="nearest"))
    notes = []
    for name, label in (("vocals", "vocal"), ("other", "instrumental")):
        if name in parts:
            notes.extend(_line(parts[name], sr, label, levels[name], floor))
    if notes and all(name in parts for name in ("vocals", "bass", "drums", "other")):
        mix = sum(parts.values())
        _audible_attacks(notes, _energy(_peaks(mix, sr, len(floor))))
    return sorted(notes, key=lambda e: e["start"])
