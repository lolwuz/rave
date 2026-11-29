"""Music-style models from the MTG (Universitat Pompeu Fabra, Essentia team),
trained on Discogs with 400 styles ("Rock---Post-Punk", "Electronic---House"...).

* Discogs-EffNet (default): 18 MB, 2 s patches, fast on CPU.
* MAEST (optional): 348 MB transformer that looks at 30 s; best accuracy, uses
  the GPU through DirectML when onnxruntime-directml is installed.

Both expect Essentia's 'TensorflowInputMusiCNN' log-mel spectrogram (16 kHz,
512/256 frames, 96 Slaney mel bands up to 8 kHz, log10(1 + 10000·power)),
which is reimplemented here in numpy. Models: CC BY-NC-SA 4.0 (non-commercial).
"""
from __future__ import annotations

import json
import os
import threading
import urllib.request

import numpy as np

MODEL_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "models")
BASE = "https://essentia.upf.edu/models/feature-extractors/"

SPECS = {
    "effnet": dict(name="Discogs-EffNet", file="discogs-effnet-bsdynamic-1.onnx", meta="discogs-effnet-bsdynamic-1.json",
                   url=BASE + "discogs-effnet/discogs-effnet-bsdynamic-1", size_mb=18, frames=128, hop=62, seconds=10.0),
    "maest": dict(name="MAEST (30 s)", file="discogs-maest-30s-pw-1.onnx", meta="discogs-maest-30s-pw-1.json",
                  url=BASE + "maest/discogs-maest-30s-pw-1", size_mb=348, frames=1876, hop=1876, seconds=30.0),
}


# ----------------------------------------------------------------------------- input features
def _hz_to_slaney(f):
    f = np.asarray(f, np.float64)
    lin = f / (200.0 / 3)
    logstep = np.log(6.4) / 27.0
    return np.where(f < 1000.0, lin, 15.0 + np.log(np.maximum(f, 1e-9) / 1000.0) / logstep)


def _slaney_to_hz(m):
    m = np.asarray(m, np.float64)
    logstep = np.log(6.4) / 27.0
    return np.where(m < 15.0, m * (200.0 / 3), 1000.0 * np.exp(logstep * (m - 15.0)))


_FB = None


def mel_filterbank(sr=16000, n_fft=512, n_mels=96, fmax=8000.0) -> np.ndarray:
    """Triangular Slaney-mel filters, each normalised to unit area ('unit_tri')."""
    global _FB
    if _FB is not None:
        return _FB
    edges = _slaney_to_hz(np.linspace(_hz_to_slaney(0.0), _hz_to_slaney(fmax), n_mels + 2))
    freqs = np.arange(n_fft // 2 + 1) * sr / n_fft
    fb = np.zeros((n_mels, len(freqs)), np.float32)
    for i in range(n_mels):
        lo, c, hi = edges[i], edges[i + 1], edges[i + 2]
        up = (freqs - lo) / max(c - lo, 1e-9)
        down = (hi - freqs) / max(hi - c, 1e-9)
        fb[i] = np.maximum(0.0, np.minimum(up, down)) * (2.0 / (hi - lo))
    _FB = fb
    return fb


def musicnn_mel(wav16k: np.ndarray) -> np.ndarray:
    """(frames, 96) log-mel spectrogram as Essentia's TensorflowInputMusiCNN."""
    x = np.pad(wav16k.astype(np.float32), (256, 256))            # first frame centred on sample 0
    n = 1 + (len(x) - 512) // 256
    if n <= 0:
        return np.zeros((0, 96), np.float32)
    idx = np.arange(512)[None, :] + 256 * np.arange(n)[:, None]
    win = (0.5 - 0.5 * np.cos(2 * np.pi * np.arange(512) / 511)).astype(np.float32)   # hann, not normalised
    power = np.abs(np.fft.rfft(x[idx] * win, axis=1)) ** 2
    mel = power @ mel_filterbank().T
    return np.log10(1.0 + 10000.0 * mel).astype(np.float32)


# ----------------------------------------------------------------------------- model
class DiscogsModel:
    def __init__(self, kind: str):
        self.kind = kind
        self.spec = SPECS[kind]
        self.session = None
        self.labels: list[str] = []
        self.provider = "CPU"
        self._lock = threading.Lock()

    @property
    def path(self):
        return os.path.join(MODEL_DIR, self.spec["file"])

    @property
    def meta_path(self):
        return os.path.join(MODEL_DIR, self.spec["meta"])

    def present(self) -> bool:
        return os.path.exists(self.path) and os.path.exists(self.meta_path)

    def load(self, prefer_gpu: bool = False):
        import onnxruntime as ort
        opts = ort.SessionOptions()
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        ort.set_default_logger_severity(3)
        self.session = None
        if prefer_gpu and "DmlExecutionProvider" in ort.get_available_providers():
            try:                                                 # try the GPU, verify with a dry run
                g = ort.SessionOptions()
                g.enable_mem_pattern = False                     # required by DirectML
                g.log_severity_level = 4
                s = ort.InferenceSession(self.path, g, providers=["DmlExecutionProvider"])
                if s.get_providers()[0] != "DmlExecutionProvider":
                    raise RuntimeError("onnxruntime fell back to the CPU")
                dummy = np.zeros((1, self.spec["frames"], 96), np.float32)
                s.run(None, {s.get_inputs()[0].name: dummy})
                self.session, self.provider = s, "GPU (DirectML)"
            except Exception:
                self.session = None                              # this graph doesn't run on DirectML
        if self.session is None:
            opts.intra_op_num_threads = 4 if self.kind == "maest" else 2   # stay light while gaming
            opts.inter_op_num_threads = 1
            opts.log_severity_level = 3
            self.session = ort.InferenceSession(self.path, opts, providers=["CPUExecutionProvider"])
            self.provider = "CPU"
        self.labels = json.load(open(self.meta_path, encoding="utf-8"))["classes"]
        self.in_name = self.session.get_inputs()[0].name
        outs = self.session.get_outputs()
        # prefer the sigmoid style probabilities over logits / embeddings
        named = [o for o in outs if o.name in ("activations", "predictions")]
        pred = named or [o for o in outs if o.shape and o.shape[-1] == 400]
        self.out_name = pred[0].name

    def predict(self, wav16k: np.ndarray) -> np.ndarray:
        """Average style probabilities (400) over the clip."""
        mel = musicnn_mel(wav16k)
        F = self.spec["frames"]
        if len(mel) < F:                                         # too short: repeat the audio
            reps = int(np.ceil(F / max(1, len(mel))))
            mel = np.tile(mel, (reps, 1))[:F] if len(mel) else np.zeros((F, 96), np.float32)
        if self.kind == "maest":
            # MAEST was trained on standardised spectrograms (dataset mean / 2·std)
            batch = ((mel[-F:] - 2.06755686098554) / (1.268292820667291 * 2))[None]
        else:
            starts = list(range(0, len(mel) - F + 1, self.spec["hop"]))
            batch = np.stack([mel[s:s + F] for s in starts])
        with self._lock:
            out = self.session.run([self.out_name], {self.in_name: batch.astype(np.float32)})[0]
        if out.min() < 0 or out.max() > 1:                       # logits -> probabilities
            out = 1.0 / (1.0 + np.exp(-out))
        return out.mean(axis=0)

    def download(self, progress_cb=None):
        os.makedirs(MODEL_DIR, exist_ok=True)
        urllib.request.urlretrieve(self.spec["url"] + ".json", self.meta_path)
        tmp = self.path + ".part"

        def hook(blocks, bs, total):
            if total > 0 and progress_cb:
                progress_cb(min(1.0, blocks * bs / total))
        urllib.request.urlretrieve(self.spec["url"] + ".onnx", tmp, hook)
        os.replace(tmp, self.path)
