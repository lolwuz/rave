"""LAION-CLAP music model as a genre backend (HTSAT-base audio encoder, checkpoint licence CC0:
free for any use, also commercial).

CLAP puts a sound and a text in the same space, so a style is found by asking which sentence
("This audio is a house song.") lies nearest to the music. No style classifier is trained:

* 400 Discogs style sentences give the detailed style (same labels as the Discogs models, so
  the concert scenes and the style mapping work unchanged),
* RAVE's ten lighting styles are also asked directly; the two answers are averaged,
* eight mood pairs ("happy, cheerful" against "serious, dark") give the moods.

models/clap_music.onnx and models/clap_music.npz are made by tools/export_clap.py. The input is
CLAP's own log-mel spectrogram (48 kHz, 1024/480 frames, 64 Slaney mel bands from 50 Hz to
14 kHz, in dB), reimplemented here in numpy.
"""
from __future__ import annotations

import os
import threading
import time

import numpy as np

MODEL_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "models")
MODEL_FILE = os.path.join(MODEL_DIR, "clap_music.onnx")
LABEL_FILE = os.path.join(MODEL_DIR, "clap_music.npz")
NAME = "CLAP music"
SIZE_MB = 268
SR = 48000
WINDOW = 10 * SR                 # the model looks at 10 s
N_FFT, HOP, N_MELS = 1024, 480, 64

MAIN_WEIGHT = 0.5                # share of the ten directly asked styles in the lighting style (rest: the 400 styles)
MOOD_GAIN = 1.2                  # how far a mood moves from 0.5 per standard deviation of its raw score
# The moods are relative: 0.5 is the median song. A median song is not a calm song, so the mood energy
# gets the average energy of a mixed library back (STYLE_ENERGY over the online genres of 169 songs).
MOOD_ENERGY_BASE = 0.45
MOOD_VALENCE_BASE = 0.0


# ----------------------------------------------------------------------------- input features
def _hz_to_mel(f):
    f = np.asarray(f, np.float64)
    logstep = np.log(6.4) / 27.0
    return np.where(f < 1000.0, f / (200.0 / 3), 15.0 + np.log(np.maximum(f, 1e-9) / 1000.0) / logstep)


def _mel_to_hz(m):
    m = np.asarray(m, np.float64)
    logstep = np.log(6.4) / 27.0
    return np.where(m < 15.0, m * (200.0 / 3), 1000.0 * np.exp(logstep * (m - 15.0)))


_FB = None


def mel_filterbank() -> np.ndarray:
    """(64, 513) triangular Slaney-mel filters from 50 Hz to 14 kHz, each with unit area."""
    global _FB
    if _FB is None:
        edges = _mel_to_hz(np.linspace(_hz_to_mel(50.0), _hz_to_mel(14000.0), N_MELS + 2))
        freqs = np.linspace(0.0, SR / 2, N_FFT // 2 + 1)
        fb = np.zeros((N_MELS, len(freqs)))
        for i in range(N_MELS):
            lo, c, hi = edges[i], edges[i + 1], edges[i + 2]
            fb[i] = np.maximum(0.0, np.minimum((freqs - lo) / (c - lo), (hi - freqs) / (hi - c))) * (2.0 / (hi - lo))
        _FB = fb
    return _FB


def log_mel(wav48k: np.ndarray) -> np.ndarray:
    """(1001, 64) log-mel spectrogram in dB of exactly 10 s, as CLAP's feature extractor makes it.
    Shorter audio is repeated ('repeatpad'), longer audio is cut at the end."""
    x = np.asarray(wav48k, np.float64)[:WINDOW]
    if 0 < len(x) < WINDOW:
        x = np.tile(x, WINDOW // len(x))
    x = np.pad(x, (0, WINDOW - len(x)))
    x = np.pad(x, (N_FFT // 2, N_FFT // 2), mode="reflect")          # frames are centred on their sample
    n = 1 + (len(x) - N_FFT) // HOP
    idx = np.arange(N_FFT)[None, :] + HOP * np.arange(n)[:, None]
    win = 0.5 - 0.5 * np.cos(2 * np.pi * np.arange(N_FFT) / N_FFT)   # periodic hann
    power = np.abs(np.fft.rfft(x[idx] * win, axis=1)) ** 2
    return (10.0 * np.log10(np.maximum(power @ mel_filterbank().T, 1e-10))).astype(np.float32)


def windows(wav48k: np.ndarray) -> list:
    """One 10 s window for audio up to 12 s (the end of it), else three: start, middle, end."""
    n = len(wav48k)
    if n <= int(WINDOW * 1.2):
        return [wav48k[-WINDOW:]]
    return [wav48k[s:s + WINDOW] for s in (0, (n - WINDOW) // 2, n - WINDOW)]


def _softmax(x):
    e = np.exp(x - x.max(axis=-1, keepdims=True))
    return e / e.sum(axis=-1, keepdims=True)


# ----------------------------------------------------------------------------- model
class ClapModel:
    sample_rate = SR
    seconds = 10.0

    def __init__(self):
        self.session = None
        self.provider = "CPU"
        self.labels: list[str] = []          # the 400 Discogs styles, "Genre---Style"
        self.moods: list[str] = []
        self._lock = threading.Lock()

    def present(self) -> bool:
        return os.path.exists(MODEL_FILE) and os.path.exists(LABEL_FILE)

    def load(self, prefer_gpu: bool = False):
        import onnxruntime as ort
        from .genre import GENRES
        z = np.load(LABEL_FILE, allow_pickle=False)
        self.scale = float(z["scale"])
        self.labels = [str(s) for s in z["styles"]]
        self.style_emb = z["style_emb"].astype(np.float32)
        self.main_emb = z["main_emb"].astype(np.float32)
        ms = [str(s) for s in z["main_style"]]
        self.main_idx = [[i for i, s in enumerate(ms) if s == g] for g in GENRES]    # label rows per lighting style
        self.moods = [str(s) for s in z["moods"]]
        self.mood_dir = (z["mood_pos"] - z["mood_neg"]).astype(np.float32)
        self.mood_mid, self.mood_spread = z["mood_cal"][:, 0], z["mood_cal"][:, 1]
        opts = ort.SessionOptions()
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        opts.intra_op_num_threads = 2                                # stay light while gaming
        opts.inter_op_num_threads = 1
        opts.log_severity_level = 3
        self.session = ort.InferenceSession(MODEL_FILE, opts, providers=["CPUExecutionProvider"])
        self.provider = "CPU"

    def download(self, progress_cb=None):
        raise RuntimeError("CLAP has no download address yet; make the files with tools/export_clap.py")

    def embed(self, wav48k: np.ndarray) -> np.ndarray:
        """(windows, 512) audio embeddings, each of length 1."""
        mel = np.stack([log_mel(w) for w in windows(wav48k)])
        with self._lock:
            return self.session.run(None, {"mel": mel})[0]

    def predict(self, wav48k: np.ndarray) -> np.ndarray:
        """One array (safe across worker threads): 400 style shares, then the moods, then the ten lighting styles."""
        e = self.embed(wav48k)
        styles = _softmax(self.scale * e @ self.style_emb.T).mean(axis=0)
        raw = (e @ self.mood_dir.T).mean(axis=0)                     # nearer to the mood than to its opposite?
        moods = 1.0 / (1.0 + np.exp(-MOOD_GAIN * (raw - self.mood_mid) / self.mood_spread))
        sim = (e @ self.main_emb.T).mean(axis=0)
        main = _softmax(self.scale * np.array([sim[ix].max() for ix in self.main_idx]))
        return np.concatenate([styles, moods, main]).astype(np.float32)

    def interpret(self, p: np.ndarray):
        from .genre import (GENRES, SPOKEN, STYLE_ENERGY, STYLE_VALENCE, GenreResult, mood_energy, mood_valence,
                            style_scores)
        labels, n = self.labels, len(self.labels)
        styles, main = p[:n], p[-len(GENRES):]
        moods = {k: float(v) for k, v in zip(self.moods, p[n:n + len(self.moods)])}
        nonmusic = np.array([l.startswith("Non-Music") for l in labels])
        spoken = np.array([l.startswith("Non-Music") and l.split("---")[1] in SPOKEN for l in labels])
        # Discogs files "Religious" under Non-Music, but it is music; here one label can take most of the share
        nosong = spoken | np.array([l == "Non-Music---Field Recording" for l in labels])
        speech_p = float(min(1.0, styles[spoken].sum()))
        music_p = float(max(0.0, 1.0 - 1.5 * styles[nosong].sum()))
        pm = np.where(nonmusic, 0.0, styles)
        order = np.argsort(-pm)[:12]
        detail = style_scores(labels, pm, order)
        scores = {g: (1 - MAIN_WEIGHT) * detail[g] + MAIN_WEIGHT * float(main[i]) for i, g in enumerate(GENRES)}
        energy = 0.35 * sum(scores[g] * STYLE_ENERGY[g] for g in GENRES) \
            + 0.65 * float(np.clip(mood_energy(moods) + MOOD_ENERGY_BASE, -1, 1))
        valence = 0.35 * sum(scores[g] * STYLE_VALENCE[g] for g in GENRES) \
            + 0.65 * float(np.clip(mood_valence(moods) + MOOD_VALENCE_BASE, -1, 1))
        r = GenreResult(scores=scores, top_labels=[(labels[i].replace("---", " › "), float(pm[i])) for i in order[:8]],
                        music_p=music_p, speech_p=speech_p, evidence=float(pm[order[:5]].sum()),
                        energy=float(np.clip(energy, -1, 1)), valence=float(np.clip(valence, -1, 1)),
                        source="ai", updated=time.time())
        r.styles = [(labels[i], float(pm[i])) for i in order]
        r.moods = moods
        return r
