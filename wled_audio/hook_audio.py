"""Verify a recording against an existing map before tracing its hooks."""
from __future__ import annotations

import numpy as np

from .analysis import Analyzer, HOP_RATE, NB
from .learn import _band_match, _ncc, _smooth

_SR = 48000
_HOP = _SR // HOP_RATE
_EDGE = HOP_RATE // 5  # maximum missing silence at either end


def _fingerprint(wave):
    """Batch Analyzer._hop's onset envelope and spectral bands, with bounded FFT memory."""
    an = Analyzer(_SR)
    n = len(wave) // _HOP
    levels = np.empty((n, NB), np.float32)
    for i in range(0, n, 512):
        start = i * _HOP - (an.n_fft - _HOP)
        samples = wave[max(0, start):min(n, i + 512) * _HOP]
        if start < 0:
            samples = np.pad(samples, (-start, 0))
        frames = np.lib.stride_tricks.sliding_window_view(samples, an.n_fft)[::_HOP]
        spec = np.fft.rfft(frames * an.window)
        power = (spec.real**2 + spec.imag**2) / an.n_fft
        energy = np.diff(np.cumsum(power, axis=1)[:, an.edges-1], axis=1)
        levels[i:i+512] = 10 * np.log10(energy + 1e-10)
    rises = np.maximum(0., np.diff(levels, axis=0, prepend=an.db_prev[None, :]))
    env = .5 * rises.mean(axis=1) + .5 * rises[:, an.kick_idx].mean(axis=1)
    return env, levels


def _bands(levels):
    # Approximate Analyzer's decaying reference so a common kick pattern
    # cannot by itself confirm a recording with different instruments.
    decay = np.arange(len(levels), dtype=np.float32)[:, None] * .035
    ref = np.maximum.accumulate(np.maximum(levels + decay, -60.), axis=0) - decay
    ref = np.maximum(ref, ref.max(axis=1, keepdims=True) - 22.)
    return np.clip((levels - ref + 30.) / 30., 0., 1.) ** 1.6


def verified_offset(song, source, *, levels=None, replay=None):
    """Match a download or a live replay to the map. Return the shift in 10 ms hops."""
    stored = np.asarray(song.env)
    if (stored.ndim != 1 or len(stored) < 6 * HOP_RATE
            or len(source) < len(stored) - 2 * _EDGE
            or not np.isfinite(stored).all() or not np.isfinite(source).all()):
        return None
    stored, source = _smooth(stored), _smooth(source)
    # Ignore the onset of the capture itself, which can be a large discontinuity.
    edge = HOP_RATE // 2
    scores = _ncc(source, stored[edge:-edge])
    peak = int(np.argmax(scores))
    if scores[peak] < .62:
        return None
    # A repeated passage can offer two equally good placements. Only use
    # the player's song position to break a tie, never to force a match.
    pos0 = replay.pos0 if replay is not None else 0.
    expected = round((song.pos0 - pos0) * HOP_RATE) + edge
    near = np.flatnonzero(abs(np.arange(len(scores)) - expected) <= edge)
    if len(near) and scores[near].max() >= scores[peak] - .025:
        peak = int(near[np.argmax(scores[near])])
    elif np.any((abs(np.arange(len(scores)) - peak) > edge) & (scores >= scores[peak] - .025)):
        return None
    offset = peak - edge
    # Live recordings contain whole hops. Require complete coverage before
    # extracting a permanent melody. Downloads can have encoder padding.
    margin = 0 if replay is not None else _EDGE
    if offset < -margin or offset + len(stored) > len(source) + margin:
        return None

    # A good global match can hide an edit or a drifting player clock.
    # Check every active portion independently, including the last one.
    # A ten-second edit in a replay can straddle two ten-second windows
    # and leave both looking plausible. Check shorter sections on live takes.
    span = 5 if replay is not None else 10
    parts = max(3, int(np.ceil(len(stored) / (span * HOP_RATE))))
    boundaries = np.linspace(edge, len(stored)-edge, parts+1, dtype=int)
    bands = getattr(song, "bands", None)
    observed = None
    if bands is not None and np.any(bands):
        observed = replay.bands[:replay.n] / np.float32(255) if replay is not None else _bands(levels)
    shifts = []
    for a, b in zip(boundaries, boundaries[1:]):
        if stored[a:b].std() < .03 and source[a+offset:b+offset].std() < .03:
            continue
        local = _ncc(source[a+offset-_EDGE:b+offset+_EDGE], stored[a:b])
        if local[_EDGE] < .42:
            return None
        if observed is not None:
            stop = a + (b - a) // 5 * 5
            if _band_match(bands[a:stop], observed[a+offset:stop+offset]) < .52:
                return None
        shifts.append(int(np.argmax(local)) - _EDGE)
    if len(shifts) < 3 or max(shifts) - min(shifts) > 2:
        return None
    return offset


def aligned_audio(song, audio48) -> np.ndarray | None:
    """Return mono 48 kHz samples for the learned interval, or None if unverified.

    Index zero in the result corresponds to song.pos0. The map and recording
    are never modified. No time stretching or pitch correction is applied.
    """
    wave = np.asarray(audio48, dtype=np.float32)
    env = np.asarray(song.env)
    if (wave.ndim != 1 or env.ndim != 1 or len(env) < 6 * HOP_RATE
            or len(wave) < (len(env) - 2*_EDGE) * _HOP
            or not np.isfinite(wave).all() or not np.isfinite(env).all()):
        return None
    source, levels = _fingerprint(wave)
    shift = verified_offset(song, source, levels=levels)
    if shift is None:
        return None
    head = max(0, -shift)
    tail = max(0, shift + len(env) - len(source))
    # A fractional final hop can be missing due to rounding. Longer gaps
    # require actual silence in the map, never fabricate unrecorded music.
    vol = getattr(song, "vol", None)
    if ((head > 1 and (vol is None or np.any(vol[:head])))
            or (tail > 1 and (vol is None or np.any(vol[-tail:])))):
        return None
    start, stop = shift * _HOP, (shift + len(env)) * _HOP
    clip = wave[max(start, 0):stop]
    if head or tail:
        clip = np.pad(clip, (head * _HOP, max(0, stop - len(wave))))
    return clip
