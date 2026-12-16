"""Song type recognition.

Default: Discogs-EffNet (400 Discogs music styles, see discogs.py); optional
MAEST (30 s transformer, GPU); legacy: the AudioSet AST model. Styles are
mapped onto RAVE's ten lighting styles; the detailed style drives concert scenes.

Fallback (no model file): a heuristic using tempo, beat strength, bass ratio,
brightness, noisiness and onset density from the live analyzer.
"""
from __future__ import annotations

import json
import math
import os
import threading
import time
import urllib.request
from dataclasses import dataclass, field

import numpy as np

MODEL_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "models")
MODEL_FILE = os.path.join(MODEL_DIR, "ast_audioset_q8.onnx")
LABEL_FILE = os.path.join(MODEL_DIR, "config.json")
HF = "https://huggingface.co/Xenova/ast-finetuned-audioset-10-10-0.4593/resolve/main/"
MODEL_URL = HF + "onnx/model_quantized.onnx"
LABEL_URL = HF + "config.json"
MODEL_SIZE_MB = 87

GENRES = ["edm", "hiphop", "pop", "rock", "metal", "chill", "classical", "jazz", "acoustic", "latin"]
GENRE_NAMES = {
    "edm": "Electronic / EDM",
    "hiphop": "Hip-hop / R&B",
    "pop": "Pop / Dance",
    "rock": "Rock",
    "metal": "Metal / Punk",
    "chill": "Chill / Ambient",
    "classical": "Classical / Cinematic",
    "jazz": "Jazz / Blues / Soul",
    "acoustic": "Acoustic / Folk / Country",
    "latin": "Latin / Reggae / World",
    "none": "No music",
}

# AudioSet label -> {style: weight}
LABEL_MAP: dict[str, dict[str, float]] = {
    "Pop music": {"pop": 1.0},
    "Disco": {"pop": 0.6, "edm": 0.4},
    "Dance music": {"edm": 0.5, "pop": 0.5},
    "Music for children": {"pop": 0.6, "acoustic": 0.4},
    "Christmas music": {"pop": 0.5, "acoustic": 0.5},
    "Wedding music": {"pop": 0.6, "classical": 0.4},
    "Jingle (music)": {"pop": 0.5},
    "Hip hop music": {"hiphop": 1.0},
    "Rapping": {"hiphop": 0.6},
    "Beatboxing": {"hiphop": 0.6},
    "Scratching (performance technique)": {"hiphop": 0.4},
    "Rhythm and blues": {"hiphop": 0.6, "jazz": 0.4},
    "Rock music": {"rock": 1.0},
    "Rock and roll": {"rock": 1.0},
    "Progressive rock": {"rock": 0.8, "metal": 0.2},
    "Psychedelic rock": {"rock": 1.0},
    "Grunge": {"rock": 0.6, "metal": 0.4},
    "Independent music": {"rock": 0.5, "pop": 0.5},
    "Electric guitar": {"rock": 0.3},
    "Heavy metal": {"metal": 1.0},
    "Punk rock": {"metal": 0.6, "rock": 0.4},
    "Distortion": {"metal": 0.3, "rock": 0.1},
    "Electronic music": {"edm": 0.8, "chill": 0.2},
    "House music": {"edm": 1.0},
    "Techno": {"edm": 1.0},
    "Dubstep": {"edm": 1.0},
    "Drum and bass": {"edm": 1.0},
    "Electronica": {"edm": 0.6, "chill": 0.4},
    "Electronic dance music": {"edm": 1.0},
    "Trance music": {"edm": 1.0},
    "Synthesizer": {"edm": 0.2},
    "Drum machine": {"edm": 0.2, "hiphop": 0.1},
    "Ambient music": {"chill": 1.0},
    "New-age music": {"chill": 1.0},
    "Background music": {"chill": 0.6},
    "Lullaby": {"chill": 0.6, "acoustic": 0.4},
    "Classical music": {"classical": 1.0},
    "Opera": {"classical": 1.0},
    "Soundtrack music": {"classical": 0.7, "chill": 0.3},
    "Theme music": {"classical": 0.5, "pop": 0.5},
    "Video game music": {"classical": 0.4, "edm": 0.3, "chill": 0.3},
    "Orchestra": {"classical": 0.4},
    "Violin, fiddle": {"classical": 0.2, "acoustic": 0.1},
    "Piano": {"classical": 0.15, "jazz": 0.15},
    "Jazz": {"jazz": 1.0},
    "Blues": {"jazz": 1.0},
    "Swing music": {"jazz": 1.0},
    "Soul music": {"jazz": 0.7, "hiphop": 0.3},
    "Funk": {"jazz": 0.6, "hiphop": 0.2, "pop": 0.2},
    "Gospel music": {"jazz": 0.8},
    "Christian music": {"jazz": 0.4, "pop": 0.3},
    "A capella": {"jazz": 0.5, "classical": 0.3},
    "Saxophone": {"jazz": 0.3},
    "Country": {"acoustic": 1.0},
    "Bluegrass": {"acoustic": 1.0},
    "Folk music": {"acoustic": 1.0},
    "Traditional music": {"acoustic": 0.6, "latin": 0.4},
    "Acoustic guitar": {"acoustic": 0.3},
    "Reggae": {"latin": 1.0},
    "Ska": {"latin": 0.7, "rock": 0.3},
    "Music of Latin America": {"latin": 1.0},
    "Salsa music": {"latin": 1.0},
    "Flamenco": {"latin": 1.0},
    "Music of Africa": {"latin": 1.0},
    "Afrobeat": {"latin": 1.0},
    "Middle Eastern music": {"latin": 1.0},
    "Music of Asia": {"latin": 0.8},
    "Carnatic music": {"latin": 0.8},
    "Music of Bollywood": {"latin": 0.6, "pop": 0.4},
}
MOOD_LABELS = ["Happy music", "Funny music", "Sad music", "Tender music",
               "Exciting music", "Angry music", "Scary music"]


def mood_energy(m: dict) -> float:
    """-1 calm .. +1 energetic, from the mood heads."""
    up = m.get("aggressive", 0) + m.get("party", 0) + 0.5 * m.get("danceability", 0)
    down = m.get("relaxed", 0) + 0.5 * m.get("sad", 0) + 0.3 * m.get("acoustic", 0)
    return float(np.clip(up / 2.5 * 2.0 - down / 1.8 * 2.0, -1, 1))


def mood_valence(m: dict) -> float:
    """-1 dark / sad .. +1 happy / bright."""
    up = m.get("happy", 0) + 0.5 * m.get("party", 0)
    down = m.get("sad", 0) + 0.5 * m.get("aggressive", 0)
    return float(np.clip((up - down) / 1.5 * 1.6, -1, 1))


def mood_words(m: dict) -> str:
    """Two or three words for the UI, strongest first."""
    words = {"aggressive": "aggressive", "party": "party", "happy": "happy", "sad": "sad",
             "relaxed": "relaxed", "danceability": "danceable", "acoustic": "acoustic", "electronic": "electronic"}
    top = sorted(((v, k) for k, v in m.items() if v >= 0.55), reverse=True)[:3]
    return " · ".join(words[k] for _, k in top)


@dataclass
class GenreResult:
    genre: str = "none"               # current (smoothed) style
    confidence: float = 0.0
    scores: dict = field(default_factory=dict)   # style -> smoothed share
    top_labels: list = field(default_factory=list)  # [(label, p)] raw from the model
    music_p: float = 0.0
    speech_p: float = 0.0
    evidence: float = 0.0             # total genre-label probability (how sure the model is it's a genre at all)
    energy: float = 0.0               # mood: -1 calm .. +1 energetic
    valence: float = 0.0              # mood: -1 dark/sad .. +1 happy
    source: str = "heuristic"         # "ai" or "heuristic"
    styles: list = field(default_factory=list)   # [(Discogs "Genre---Style", p)] when a Discogs model is used
    moods: dict = field(default_factory=dict)    # Essentia mood heads: {"sad": p, "party": p, ...}
    updated: float = 0.0


# --------------------------------------------------------------------------- fbank
def kaldi_fbank(wav: np.ndarray, sr: int = 16000, n_mels: int = 128) -> np.ndarray:
    """Numpy port of torchaudio.compliance.kaldi.fbank with the settings used by
    ASTFeatureExtractor (hanning window, 25 ms / 10 ms, no dither, htk mel)."""
    flen, fshift, nfft = 400, 160, 512
    if len(wav) < flen:
        wav = np.pad(wav, (0, flen - len(wav)))
    n = 1 + (len(wav) - flen) // fshift
    idx = np.arange(flen)[None, :] + fshift * np.arange(n)[:, None]
    frames = wav[idx].astype(np.float64)
    frames -= frames.mean(axis=1, keepdims=True)                       # remove DC
    prev = np.concatenate([frames[:, :1], frames[:, :-1]], axis=1)
    frames = frames - 0.97 * prev                                       # pre-emphasis
    win = 0.5 - 0.5 * np.cos(2 * np.pi * np.arange(flen) / (flen - 1))  # symmetric hann
    frames *= win
    spec = np.abs(np.fft.rfft(frames, nfft)) ** 2                      # (n, 257)

    def mel(f):
        return 1127.0 * np.log(1.0 + f / 700.0)

    lo, hi = mel(20.0), mel(sr / 2)
    delta = (hi - lo) / (n_mels + 1)
    fft_mel = mel(sr / nfft * np.arange(nfft // 2))
    i = np.arange(n_mels)[:, None]
    left, center, right = lo + i * delta, lo + (i + 1) * delta, lo + (i + 2) * delta
    up = (fft_mel[None, :] - left) / (center - left)
    down = (right - fft_mel[None, :]) / (right - center)
    banks = np.maximum(0.0, np.minimum(up, down))
    banks = np.pad(banks, ((0, 0), (0, 1)))                             # (128, 257)
    mel_e = spec @ banks.T
    return np.log(np.maximum(mel_e, np.finfo(np.float32).eps)).astype(np.float32)


def ast_input(wav16k: np.ndarray) -> np.ndarray:
    fb = kaldi_fbank(wav16k)
    if fb.shape[0] < 1024:
        fb = np.pad(fb, ((0, 1024 - fb.shape[0]), (0, 0)))
    else:
        fb = fb[:1024]
    fb = (fb - (-4.2677393)) / (4.5689974 * 2)
    return fb[None].astype(np.float32)


# --------------------------------------------------------------------------- classifier
class ASTModel:
    """Legacy general-audio model (AudioSet). Kept as a fallback."""
    def __init__(self):
        self.session = None
        self.labels: list[str] = []
        self.status = "not loaded"
        self.download_progress: float | None = None
        self._lock = threading.Lock()

    @property
    def available(self) -> bool:
        return self.session is not None

    def model_present(self) -> bool:
        return os.path.exists(MODEL_FILE) and os.path.exists(LABEL_FILE)

    def load(self) -> bool:
        if not self.model_present():
            self.status = "AI model not downloaded (heuristic mode)"
            return False
        try:
            import onnxruntime as ort
            opts = ort.SessionOptions()
            opts.intra_op_num_threads = 2          # stay light while gaming
            opts.inter_op_num_threads = 1
            opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
            self.session = ort.InferenceSession(MODEL_FILE, opts, providers=["CPUExecutionProvider"])
            cfg = json.load(open(LABEL_FILE, encoding="utf-8"))
            id2 = cfg["id2label"]
            self.labels = [id2[str(i)] for i in range(len(id2))]
            self._build_maps()
            self.status = "AI model ready"
            return True
        except Exception as e:
            self.session = None
            self.status = f"AI model failed to load: {e}"
            return False

    def _build_maps(self):
        L = {name: i for i, name in enumerate(self.labels)}
        self.W = np.zeros((len(self.labels), len(GENRES)), np.float32)
        for name, m in LABEL_MAP.items():
            if name in L:
                for g, w in m.items():
                    self.W[L[name], GENRES.index(g)] = w
        self.mood_idx = {m: L[m] for m in MOOD_LABELS if m in L}
        self.music_idx = L.get("Music")
        self.speech_idx = L.get("Speech")
        self.relevant = np.where(self.W.sum(axis=1) > 0)[0]

    def download(self, done_cb=None):
        """Download the model in a background thread (from Hugging Face)."""
        def run():
            try:
                os.makedirs(MODEL_DIR, exist_ok=True)
                urllib.request.urlretrieve(LABEL_URL, LABEL_FILE)
                tmp = MODEL_FILE + ".part"

                def hook(blocks, bs, total):
                    if total > 0:
                        self.download_progress = min(1.0, blocks * bs / total)
                urllib.request.urlretrieve(MODEL_URL, tmp, hook)
                os.replace(tmp, MODEL_FILE)
                self.download_progress = None
                ok = self.load()
            except Exception as e:
                self.download_progress = None
                self.status = f"Download failed: {e}"
                ok = False
            if done_cb:
                done_cb(ok)
        threading.Thread(target=run, daemon=True).start()

    def predict(self, wav16k: np.ndarray) -> np.ndarray:
        with self._lock:
            x = ast_input(wav16k)
            name = self.session.get_inputs()[0].name
            logits = self.session.run(None, {name: x})[0][0]
        return 1.0 / (1.0 + np.exp(-logits))

    def interpret(self, p: np.ndarray) -> GenreResult:
        raw = p @ self.W
        # genre labels are the strongest evidence; square to sharpen
        s = raw ** 1.5
        tot = s.sum()
        scores = {g: float(s[i] / tot) if tot > 0 else 0.0 for i, g in enumerate(GENRES)}
        mood = {m: float(p[i]) for m, i in self.mood_idx.items()}
        energy = (mood.get("Exciting music", 0) + mood.get("Angry music", 0) + 0.5 * mood.get("Happy music", 0)
                  - mood.get("Sad music", 0) - mood.get("Tender music", 0))
        valence = (mood.get("Happy music", 0) + mood.get("Funny music", 0) + 0.3 * mood.get("Exciting music", 0)
                   - mood.get("Sad music", 0) - 0.5 * mood.get("Angry music", 0) - mood.get("Scary music", 0))
        music_p = float(p[self.music_idx]) if self.music_idx is not None else 1.0
        speech_p = float(p[self.speech_idx]) if self.speech_idx is not None else 0.0
        order = np.argsort(-p)[:8]
        top = [(self.labels[i], float(p[i])) for i in order]
        return GenreResult(scores=scores, top_labels=top, music_p=music_p, speech_p=speech_p,
                           evidence=float(raw.sum()),
                           energy=float(np.clip(energy * 2, -1, 1)), valence=float(np.clip(valence * 2, -1, 1)),
                           source="ai", updated=time.time())



# Discogs parent genre -> RAVE styles
PARENT_MAP = {
    "Blues": {"jazz": 0.8, "rock": 0.2}, "Brass & Military": {"classical": 1.0}, "Children's": {"pop": 1.0},
    "Classical": {"classical": 1.0}, "Electronic": {"edm": 1.0}, "Folk, World, & Country": {"acoustic": 0.8, "latin": 0.2},
    "Funk / Soul": {"jazz": 0.6, "hiphop": 0.2, "pop": 0.2}, "Hip Hop": {"hiphop": 1.0}, "Jazz": {"jazz": 1.0},
    "Latin": {"latin": 1.0}, "Pop": {"pop": 1.0}, "Reggae": {"latin": 1.0}, "Rock": {"rock": 1.0},
    "Stage & Screen": {"classical": 0.7, "chill": 0.3},
}
STYLE_ENERGY = {"edm": 0.6, "metal": 0.85, "rock": 0.45, "hiphop": 0.3, "pop": 0.3, "latin": 0.4, "jazz": -0.1,
                "acoustic": -0.3, "chill": -0.7, "classical": -0.4}
STYLE_VALENCE = {"edm": 0.2, "metal": -0.5, "rock": 0.0, "hiphop": 0.0, "pop": 0.5, "latin": 0.6, "jazz": 0.1,
                 "acoustic": 0.2, "chill": 0.0, "classical": 0.0}
SPOKEN = ("Audiobook", "Comedy", "Dialogue", "Interview", "Monolog", "Poetry", "Radioplay", "Spoken Word", "Education",
          "Political", "Promotional")


def style_scores(labels: list, pm: np.ndarray, order) -> dict:
    """Detailed Discogs styles ("Rock---Post-Punk", share) -> shares of RAVE's lighting styles."""
    from .online import style_weights
    acc = {}
    for i in order:
        w = float(pm[i])
        parent, style = labels[i].split("---", 1)
        sw = style_weights(style)
        pw = PARENT_MAP.get(parent, {})
        mix = {}
        if sw:
            for g, v in sw.items():
                mix[g] = mix.get(g, 0.0) + 0.65 * v
            for g, v in pw.items():
                mix[g] = mix.get(g, 0.0) + 0.35 * v
        else:
            mix = dict(pw)
        for g, v in mix.items():
            acc[g] = acc.get(g, 0.0) + w * v
    tot = sum(acc.values())
    return {g: acc.get(g, 0.0) / tot if tot > 0 else 0.0 for g in GENRES}


class GenreClassifier:
    """Chooses and runs the genre model: Discogs-EffNet (default), MAEST (optional,
    GPU), CLAP (optional, free licence) or the legacy AudioSet model; falls back automatically."""

    BACKENDS = ("effnet", "maest", "clap", "ast")

    def __init__(self, backend: str = "effnet"):
        self.backend = backend
        self.impl = None
        self.kind = None
        self.status = "not loaded"
        self.download_progress: float | None = None
        self.downloading: str | None = None

    # ---- state
    @property
    def available(self) -> bool:
        return self.impl is not None

    @property
    def window_seconds(self) -> float:
        if self.kind in ("effnet", "maest"):
            from .discogs import SPECS
            return SPECS[self.kind]["seconds"]
        if self.kind == "clap":
            return self.impl.seconds
        return 10.24

    @property
    def sample_rate(self) -> int:
        """The rate predict() wants its audio in."""
        return getattr(self.impl, "sample_rate", 16000)

    @property
    def name(self) -> str:
        if self.kind == "clap":
            from .clap import NAME
            return NAME
        from .discogs import SPECS
        return SPECS[self.kind]["name"] if self.kind in SPECS else ("AudioSet AST" if self.kind == "ast" else "none")

    def present(self, kind: str) -> bool:
        if kind == "ast":
            return os.path.exists(MODEL_FILE) and os.path.exists(LABEL_FILE)
        if kind == "clap":
            from .clap import ClapModel
            return ClapModel().present()
        from .discogs import DiscogsModel
        return DiscogsModel(kind).present()

    def model_present(self) -> bool:
        return any(self.present(k) for k in self.BACKENDS)

    # ---- loading
    def load(self, backend: str | None = None) -> bool:
        if backend:
            self.backend = backend
        order = [self.backend] + [k for k in ("effnet", "ast") if k != self.backend]
        for kind in order:
            if not self.present(kind):
                continue
            try:
                if kind == "ast":
                    m = ASTModel()
                    if not m.load():
                        continue
                elif kind == "clap":
                    from .clap import ClapModel
                    m = ClapModel()
                    m.load()
                else:
                    from .discogs import DiscogsModel
                    m = DiscogsModel(kind)
                    m.load(prefer_gpu=(kind == "maest"))
                self.impl, self.kind = m, kind
                extra = f" on {m.provider}" if kind != "ast" else ""
                fallback = "" if kind == self.backend else f" (selected model not available)"
                self.status = f"{self.name} ready{extra}{fallback}"
                return True
            except Exception as e:
                self.status = f"{kind} failed to load: {e}"
        self.impl, self.kind = None, None
        self.status = "No AI model downloaded (heuristic mode)"
        return False

    def download(self, kind: str | None = None, done_cb=None):
        kind = kind or self.backend

        def run():
            self.downloading = kind
            try:
                if kind == "ast":
                    m = ASTModel()
                    m.download_progress = None
                    os.makedirs(MODEL_DIR, exist_ok=True)
                    urllib.request.urlretrieve(LABEL_URL, LABEL_FILE)
                    urllib.request.urlretrieve(MODEL_URL, MODEL_FILE + ".part",
                                               lambda b, bs, t: setattr(self, "download_progress", min(1.0, b * bs / t)) if t > 0 else None)
                    os.replace(MODEL_FILE + ".part", MODEL_FILE)
                elif kind == "clap":
                    from .clap import ClapModel
                    ClapModel().download(lambda f: setattr(self, "download_progress", f))
                else:
                    from .discogs import DiscogsModel
                    DiscogsModel(kind).download(lambda f: setattr(self, "download_progress", f))
                self.download_progress = None
                ok = self.load(kind)
            except Exception as e:
                self.download_progress = None
                self.status = f"Download failed: {e}"
                ok = False
            self.downloading = None
            if done_cb:
                done_cb(ok)
        threading.Thread(target=run, daemon=True).start()

    # ---- inference
    def predict(self, wav: np.ndarray) -> np.ndarray:
        """wav: mono audio at self.sample_rate."""
        return self.impl.predict(wav)

    def interpret(self, p: np.ndarray) -> GenreResult:
        if self.kind in ("ast", "clap"):
            return self.impl.interpret(p)
        return self._interpret_discogs(p)

    def _interpret_discogs(self, p: np.ndarray) -> GenreResult:
        from .discogs import MOOD_KEYS
        labels = self.impl.labels
        moods = {}
        if len(p) == len(labels) + len(MOOD_KEYS):          # mood heads ride along after the styles
            moods = {k: float(v) for k, v in zip(MOOD_KEYS, p[len(labels):])}
            p = p[:len(labels)]
        nonmusic = np.array([l.startswith("Non-Music") for l in labels])
        spoken = np.array([l.startswith("Non-Music") and l.split("---")[1] in SPOKEN for l in labels])
        speech_p = float(min(1.0, p[spoken].sum()))
        music_p = float(max(0.0, 1.0 - 1.5 * p[nonmusic].sum()))
        pm = np.where(nonmusic, 0.0, p)
        order = np.argsort(-pm)[:12]
        scores = style_scores(labels, pm, order)
        energy = sum(scores[g] * STYLE_ENERGY[g] for g in GENRES)
        valence = sum(scores[g] * STYLE_VALENCE[g] for g in GENRES)
        if moods:
            energy = 0.35 * energy + 0.65 * mood_energy(moods)
            valence = 0.35 * valence + 0.65 * mood_valence(moods)
        top = [(labels[i].replace("---", " › "), float(pm[i])) for i in order[:8]]
        styles = [(labels[i], float(pm[i])) for i in order[:12]]
        r = GenreResult(scores=scores, top_labels=top, music_p=music_p, speech_p=speech_p,
                        evidence=float(pm[order[:5]].sum()), energy=float(np.clip(energy, -1, 1)),
                        valence=float(np.clip(valence, -1, 1)), source="ai", updated=time.time())
        r.styles = styles
        r.moods = moods
        return r


def heuristic_scores(st: dict) -> dict:
    bpm, conf = st["bpm"], st["beat_conf"]
    onset, bass, cen = st["onset_rate"], st["bass_ratio"], st["centroid"]
    flat, dyn = st["flatness"], st["dyn"]
    s = {g: 0.15 for g in GENRES}
    if conf > 0.3 and 115 <= bpm <= 152 and bass > 0.3:
        s["edm"] += 1.2
    if (68 <= bpm <= 102 or 135 <= bpm <= 175) and bass > 0.4 and onset < 4.5:
        s["hiphop"] += 1.0
    if flat > 0.22 and cen > 0.5 and onset > 3.5:
        s["rock"] += 0.8
        if flat > 0.32 and bpm > 130:
            s["metal"] += 1.0
    if conf < 0.18 and onset < 2.5:
        s["chill"] += 0.9
        if dyn > 7 and bass < 0.25:
            s["classical"] += 1.0
    if conf > 0.2 and 92 <= bpm <= 132:
        s["pop"] += 0.7
    if bass < 0.25 and 0.3 < cen < 0.6 and 1.5 < onset < 4:
        s["acoustic"] += 0.6
        s["jazz"] += 0.4
    tot = sum(s.values())
    return {g: v / tot for g, v in s.items()}


class GenreTracker:
    """Smooths per-window predictions into a stable 'current style' with
    hysteresis, and resets quickly when a new song starts."""

    def __init__(self):
        self.result = GenreResult()
        self.smoothed: dict | None = None
        self.pending: str | None = None
        self.song_start = time.time()
        self.song_results: list = []     # every AI check of this song (for song learning)
        self.online: dict | None = None  # genre shares from the online lookup
        self.last_styles: list = []      # latest detailed Discogs styles [(label, p)]
        self.last_moods: dict = {}       # latest mood-head output (smoothed)
        self.online_info: dict | None = None

    ONLINE_WEIGHT = 0.75     # how much the online genre (what the artist *is*) counts vs what the AI hears

    def song_changed(self):
        # A learned result tells the worker to skip inference. Carrying it into
        # the next song silenced recognition and blended in the last track's mood.
        self.result = GenreResult()
        self.smoothed = None
        self.pending = None
        self.song_start = time.time()
        self.song_results = []
        self.online = None
        self.online_info = None
        self.last_styles = []
        self.last_moods = {}

    def _blend(self, heard: dict) -> dict:
        if not self.online:
            return dict(heard)
        w = self.ONLINE_WEIGHT if heard else 1.0
        return {g: w * self.online.get(g, 0.0) + (1 - w) * heard.get(g, 0.0) for g in GENRES}

    def preset(self, genre: str, scores: dict, energy: float, valence: float):
        """A learned song: we already know its style; no need to guess."""
        scores = self._blend(scores or {}) if getattr(self, "online", None) else dict(scores or {})
        if scores:
            genre = max(scores, key=scores.get)
        self.smoothed = dict(scores) if scores else None
        self.pending = None
        self.result = GenreResult(genre=genre, confidence=scores.get(genre, 1.0), scores=dict(scores),
                                  music_p=1.0, energy=energy, valence=valence, source="learned",
                                  updated=time.time())

    def set_online(self, info: dict):
        """Online genre arrived (MusicBrainz/Deezer): blend it in and decide right away."""
        self.online = info["scores"]
        self.online_info = info
        old = self.result
        scores = self._blend(self.smoothed or {})
        self.smoothed = dict(scores)
        self.pending = None
        genre = max(scores, key=scores.get)
        src = "learned" if old.source == "learned" else "online"
        self.result = GenreResult(genre=genre, confidence=scores[genre], scores=scores, top_labels=old.top_labels,
                                  music_p=old.music_p or 1.0, speech_p=old.speech_p, energy=old.energy,
                                  valence=old.valence, source=src, updated=time.time())

    def update(self, r: GenreResult):
        age = time.time() - self.song_start
        if r.source in ("ai", "preview"):
            self.song_results.append((dict(r.scores), r.music_p, r.speech_p, r.energy, r.valence))
            if getattr(r, "styles", None):
                self.last_styles = list(r.styles)
            if getattr(r, "moods", None):
                lm = self.last_moods
                self.last_moods = {k: (0.6 * lm[k] + 0.4 * v if k in lm else v) for k, v in r.moods.items()}
        talk = r.source in ("ai", "preview") and (r.music_p < 0.2 or (r.speech_p > 0.35 and r.speech_p > r.music_p)
                                     or r.evidence < 0.03)
        if not talk and getattr(self, "online", None):
            r.scores = self._blend(r.scores)
        if talk:   # speech, a video with a music bed, game sounds...
            r.scores = {g: 0.0 for g in GENRES}
            new = "none"
        else:
            if self.smoothed is None:
                self.smoothed = dict(r.scores)
            else:
                a = 0.55 if age < 25 else 0.3
                for g in GENRES:
                    self.smoothed[g] = (1 - a) * self.smoothed.get(g, 0) + a * r.scores.get(g, 0)
            new = max(self.smoothed, key=self.smoothed.get)
        cur = self.result.genre
        if new != cur:
            # switch immediately early in a song or when clearly dominant, else after 2 votes
            lead = (self.smoothed or {}).get(new, 0) - (self.smoothed or {}).get(cur, 0)
            if cur == "none" or age < 15 or lead > 0.15 or self.pending == new:
                cur = new
                self.pending = None
            else:
                self.pending = new
        else:
            self.pending = None
        r.genre = cur
        r.scores = dict(self.smoothed) if self.smoothed else r.scores
        r.confidence = r.scores.get(cur, 0.0) if cur != "none" else 1 - r.music_p
        # keep mood smooth too
        old = self.result
        if old.updated:
            r.energy = 0.6 * old.energy + 0.4 * r.energy
            r.valence = 0.6 * old.valence + 0.4 * r.valence
        self.result = r
        return r


class GenreWorker(threading.Thread):
    """Background thread: every few seconds classify the latest audio."""

    def __init__(self, engine, interval: float = 4.0):
        super().__init__(daemon=True)
        self.engine = engine
        self.interval = interval
        self.classifier = GenreClassifier(engine.s.get("genre_model", "effnet"))
        self.tracker = GenreTracker()
        self.running = True
        self.last_ms = 0.0
        self.use_ai = True
        self._want = None

    def switch_model(self, kind: str):
        """Called from the UI; the reload happens on this worker thread."""
        self._want = kind

    def run(self):
        self.classifier.load()
        # Load the beat model now too, at startup. Building an ONNX session holds the GIL the
        # whole time (~0.9 s with DirectML), freezing every thread including the visualizer;
        # loaded lazily, that happened at the first song analysis, in the middle of the show.
        try:
            from .beats import TRACKER
            TRACKER.available
        except Exception:
            pass
        while self.running:
            if self._want and self._want != self.classifier.kind and self.classifier.present(self._want):
                self.classifier.load(self._want)
            self._want = None
            # check often at the start of a song, then relax once the style is settled
            age = time.time() - self.tracker.song_start
            start = self.tracker.song_start
            due = start + 3.05 if age < 3 else time.time() + (self.interval if age < 40 else self.interval * 2.5)
            while self.running and start == self.tracker.song_start and time.time() < due:
                time.sleep(min(0.25, max(0.0, due - time.time())))
            if not self.running or start != self.tracker.song_start:
                continue
            try:
                self.step()
            except Exception as e:  # never let classification kill the app
                self.classifier.status = f"Classifier error: {e}"

    def step(self):
        eng = self.engine
        if eng.capture is None or eng.analyzer is None or eng.analyzer.silent:
            return
        if eng.s.get("source") == "screen":     # no music show running: save the CPU
            return
        if self.tracker.result.source == "learned":   # learned song: style already known
            return
        rate = eng.capture.rate
        start = self.tracker.song_start
        since_song = time.time() - start
        win = self.classifier.window_seconds if self.classifier.available else 10.24
        secs = max(3.0, min(win, since_song))
        if since_song < 3.0:
            return
        x = eng.capture.ring.latest(int(rate * secs))
        if len(x) < rate * 2 or float(np.sqrt(np.mean(x ** 2))) < 1e-4:
            return
        if self.use_ai and self.classifier.available:
            sr = self.classifier.sample_rate
            wav = x
            if rate != sr:
                from scipy.signal import resample_poly
                g = math.gcd(sr, rate)
                wav = resample_poly(x, sr // g, rate // g).astype(np.float32)
            t0 = time.perf_counter()
            p = self.classifier.predict(wav)
            self.last_ms = (time.perf_counter() - t0) * 1000
            r = self.classifier.interpret(p)
        else:
            r = GenreResult(scores=heuristic_scores(eng.analyzer.stat), music_p=1.0,
                            source="heuristic", updated=time.time())
            st = eng.analyzer.stat
            r.energy = float(np.clip((st["onset_rate"] - 3) / 3, -1, 1))
        # A track change or a full-song map may have arrived during inference.
        if self.tracker.song_start == start and self.tracker.result.source != "learned":
            self.tracker.update(r)
