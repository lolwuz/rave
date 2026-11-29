"""Beat and downbeat tracking with Beat This! (Foscarin, Schlüter & Widmer, ISMIR 2024,
CPJKU, MIT licence), run through onnxruntime.

Used offline, where the whole audio is known: the 30 s preview of a new song and the
recording of a song being learned. It finds beats and the "1" of each bar far more
reliably than the onset-autocorrelation grid (no double/half tempo, real downbeats).

models/beat_this.onnx is made by tools/export_beat_this.py. Without it RAVE falls back
to its own beat grid. Input: log-mel frames (22.05 kHz, 1024 FFT, hop 441 = 50 fps,
128 Slaney bands 30 Hz-11 kHz, log1p(1000 * magnitude)), reimplemented here in numpy.
"""
from __future__ import annotations

import os
import threading

import numpy as np

from .discogs import MODEL_DIR, _hz_to_slaney, _slaney_to_hz

PATH = os.path.join(MODEL_DIR, "beat_this.onnx")
SR, N_FFT, HOP, N_MELS, FPS = 22050, 1024, 441, 128, 50
CHUNK, BORDER = 1500, 6


def _filterbank() -> np.ndarray:
    freqs = np.linspace(0, SR // 2, N_FFT // 2 + 1)
    m = np.linspace(_hz_to_slaney(30.0), _hz_to_slaney(11000.0), N_MELS + 2)
    f = _slaney_to_hz(m)
    fd = np.diff(f)
    slopes = f[None, :] - freqs[:, None]
    down = -slopes[:, :-2] / fd[:-1]
    up = slopes[:, 2:] / fd[1:]
    return np.maximum(0.0, np.minimum(down, up)).astype(np.float32)      # (513, 128)


_FB = None
_WIN = (0.5 - 0.5 * np.cos(2 * np.pi * np.arange(N_FFT) / N_FFT)).astype(np.float32)  # periodic Hann


def log_mel(x22: np.ndarray) -> np.ndarray:
    """(frames, 128) Beat This input spectrogram for mono 22.05 kHz audio."""
    global _FB
    if _FB is None:
        _FB = _filterbank()
    x = np.pad(x22.astype(np.float32), N_FFT // 2, mode="reflect")
    n = 1 + (len(x) - N_FFT) // HOP
    out = np.empty((n, N_MELS), np.float32)
    for s in range(0, n, 2000):                               # in blocks: bounded memory
        e = min(n, s + 2000)
        idx = (np.arange(s, e) * HOP)[:, None] + np.arange(N_FFT)[None, :]
        mag = np.abs(np.fft.rfft(x[idx] * _WIN, axis=1)) / np.sqrt(N_FFT)
        out[s:e] = np.log1p(1000.0 * (mag.astype(np.float32) @ _FB))
    return out


def _dedup(frames: np.ndarray) -> np.ndarray:
    res, p, c = [], None, 0
    for q in frames.astype(float):
        if p is not None and q - p <= 1:
            c += 1
            p += (q - p) / c
        else:
            if p is not None:
                res.append(p)
            p, c = q, 1
    if p is not None:
        res.append(p)
    return np.array(res)


def _peaks(logits: np.ndarray) -> np.ndarray:
    pad = np.pad(logits, 3, constant_values=-1000.0)
    win = np.lib.stride_tricks.sliding_window_view(pad, 7).max(axis=1)
    return _dedup(np.nonzero((logits == win) & (logits > 0))[0]) / FPS


def _thin(beats: np.ndarray, logits: np.ndarray) -> np.ndarray:
    """Drop double detections (two beats much closer than the beat period): keep the
    more confident one."""
    if len(beats) < 4:
        return beats
    ibi = float(np.median(np.diff(beats)))
    conf = logits[np.clip(np.round(beats * FPS).astype(int), 0, len(logits) - 1)]
    keep = [0]
    for i in range(1, len(beats)):
        j = keep[-1]
        if beats[i] - beats[j] < 0.55 * ibi:
            if conf[i] > conf[j]:
                keep[-1] = i
        else:
            keep.append(i)
    return beats[keep]


def _fill_gaps(beats: np.ndarray) -> np.ndarray:
    """Quiet passages can lose a few beats: put them back on the local grid."""
    if len(beats) < 4:
        return beats
    ibi = float(np.median(np.diff(beats)))
    out = [beats[0]]
    for x in beats[1:]:
        gap = x - out[-1]
        k = int(round(gap / ibi))
        if k >= 2 and abs(gap / k - ibi) < 0.08 * ibi:
            out.extend(out[-1] + gap * np.arange(1, k) / k)
        out.append(x)
    return np.array(out)


def _logsig(x):
    return -np.logaddexp(0.0, -x)


def bar_lines(beats: np.ndarray, down_logits: np.ndarray, meters=(4, 3, 6, 5, 7),
              extra: np.ndarray | None = None) -> tuple[np.ndarray, int]:
    """Downbeats with a steady meter: a small Viterbi over "position in the bar" per beat.
    Bars advance one beat at a time; restarting a bar early costs a lot, so a single
    stray downbeat guess can't break the grid. `extra` (log-odds per beat) adds other
    evidence for a "1", e.g. where the song's loudness / bass change. Returns (indices of
    the downbeats in `beats`, beats per bar)."""
    fr = np.clip(np.round(beats * FPS).astype(int), 0, len(down_logits) - 1)
    lo, hi = np.clip(fr - 2, 0, None), np.clip(fr + 3, None, len(down_logits))
    dl = np.array([down_logits[a:b].max() for a, b in zip(lo, hi)], np.float64)
    if extra is not None:
        dl = dl + extra
    on, off = _logsig(dl), _logsig(-dl)
    prior = {4: 0.0, 3: -3.0, 6: -6.0, 5: -8.0, 7: -8.0}
    best = None
    for M in meters:
        n = len(beats)
        score = np.full(M, -1e9)
        score[:] = off[0]
        score[0] = on[0]
        back = np.zeros((n, M), np.int64)
        for i in range(1, n):
            new = np.empty(M)
            # advance: position p-1 -> p ; position M-1 -> 0 (bar complete)
            adv = np.roll(score, 1)
            new[:] = adv
            back[i] = (np.arange(M) - 1) % M
            reset = score.max() - 20.0                    # early bar restart (penalised)
            if reset > new[0]:
                new[0], back[i, 0] = reset, int(np.argmax(score))
            new += off[i]
            new[0] += on[i] - off[i]
            score = new
        total = float(score.max()) + prior.get(M, -8.0)
        if best is None or total > best[0]:
            st = np.empty(n, np.int64)
            st[-1] = int(np.argmax(score))
            for i in range(n - 1, 0, -1):
                st[i - 1] = back[i, st[i]]
            best = (total, M, st)
    _, M, st = best
    return np.nonzero(st == 0)[0], M


class BeatTracker:
    def __init__(self):
        self.session = None
        self.provider = ""
        self._lock = threading.Lock()
        self._tried = False
        self.last_meter = 4

    @staticmethod
    def present() -> bool:
        return os.path.exists(PATH)

    def _load(self):
        self._tried = True
        if not self.present():
            return
        import onnxruntime as ort
        ort.set_default_logger_severity(3)
        if "DmlExecutionProvider" in ort.get_available_providers():
            try:
                g = ort.SessionOptions()
                g.enable_mem_pattern = False
                g.log_severity_level = 4
                s = ort.InferenceSession(PATH, g, providers=["DmlExecutionProvider"])
                if s.get_providers()[0] == "DmlExecutionProvider":
                    s.run(None, {"spect": np.zeros((1, CHUNK, N_MELS), np.float32)})
                    self.session, self.provider = s, "GPU (DirectML)"
                    return
            except Exception:
                pass
        o = ort.SessionOptions()
        o.intra_op_num_threads = 2                             # stay light while gaming
        o.inter_op_num_threads = 1
        o.log_severity_level = 3
        self.session = ort.InferenceSession(PATH, o, providers=["CPUExecutionProvider"])
        self.provider = "CPU"

    @property
    def available(self) -> bool:
        with self._lock:
            if not self._tried:
                try:
                    self._load()
                except Exception:
                    self.session = None
            return self.session is not None

    def logits(self, spect: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        n = len(spect)
        starts = list(range(-BORDER, n - BORDER, CHUNK - 2 * BORDER))
        if n > CHUNK - 2 * BORDER:
            starts[-1] = n - (CHUNK - BORDER)
        beat = np.full(n, -1000.0, np.float32)
        down = np.full(n, -1000.0, np.float32)
        for st in reversed(starts):                            # keep_first: earlier chunks win
            seg = spect[max(st, 0):min(st + CHUNK, n)]
            left = max(0, -st)
            chunk = np.zeros((CHUNK, N_MELS), np.float32)
            chunk[left:left + len(seg)] = seg
            with self._lock:
                b, d = self.session.run(None, {"spect": chunk[None]})
            a, e = st + BORDER, min(n, st + CHUNK - BORDER)
            beat[a:e] = b[0, BORDER:BORDER + e - a]
            down[a:e] = d[0, BORDER:BORDER + e - a]
        return beat, down

    def track(self, audio: np.ndarray, sr: int) -> tuple[np.ndarray, np.ndarray] | None:
        """Beats and downbeats in seconds, or None when the model isn't there."""
        if not self.available or len(audio) < sr * 4:
            return None
        from math import gcd
        from scipy.signal import resample_poly
        g = gcd(SR, sr)
        x = audio if sr == SR else resample_poly(audio.astype(np.float32), SR // g, sr // g)
        beats, down_l = self.track_raw(x, SR)
        if len(beats) < 8:
            return None
        di, self.last_meter = bar_lines(beats, down_l)
        return beats, beats[di]

    def track_raw(self, audio: np.ndarray, sr: int) -> tuple[np.ndarray, np.ndarray]:
        """Beats (s) and the per-frame downbeat logits (50 fps), for callers that add
        their own bar-line evidence."""
        if sr != SR:
            from math import gcd
            from scipy.signal import resample_poly
            g = gcd(SR, sr)
            audio = resample_poly(audio.astype(np.float32), SR // g, sr // g)
        beat_l, down_l = self.logits(log_mel(audio))
        return _fill_gaps(_thin(_peaks(beat_l), beat_l)), down_l


TRACKER = BeatTracker()
