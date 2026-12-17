"""Pre-listen: analyse a song's official 30-second preview before/while it plays.

When a song starts that RAVE has not learned yet, the preview MP3 (Deezer's
public API, no account) is downloaded once and analysed in about a second:
  * style / scene / theme from clean audio (EffNet or MAEST), before the live
    audio has said much;
  * tempo and beat grid (the live beat tracker gets the right BPM from the start);
  * an onset fingerprint plus the same per-hop data a learned song has.
During the first play the live audio is matched against that fingerprint; when
the previewed part comes up (usually the hook / chorus) RAVE knows exactly where
it is and plays those seconds predictively, like a learned song.
Only artist and title are sent; previews are cached per song.
"""
from __future__ import annotations

import io
import json
import math
import os
import re
import threading
import urllib.parse
import urllib.request
import zlib

import numpy as np

from .analysis import HOP_RATE, Analyzer
from .learn import LearnedSong

CACHE = os.path.join(os.environ.get("APPDATA", os.path.expanduser("~")), "WLEDAudio", "previews")
UA = {"User-Agent": "RAVE-LightShow/1.1 (WLED music light show)", "Accept": "application/json"}
SR = 48000


def _get(url: str, binary=False):
    with urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=10) as r:
        return r.read() if binary else json.load(r)


def _same_release(artist: str, title: str, got_artist: str, got_title: str) -> bool:
    """The loose search often returns a popular cover, a similarly named
    song or the original instead of a requested remix. Verify both fields
    before letting a preview set the tempo or validate a whole recording."""
    from .fullsong import _norm, _version_ok
    from .nowplaying import _alnum
    if not (_version_ok(title, got_title) and _version_ok(got_title, title)):
        return False
    if not _norm(title) or _alnum(_norm(title)) != _alnum(_norm(got_title)):
        return False

    def credits(s):
        primary = re.split(r",\s+|\s+(?:&|x|feat\.?|ft\.?|with)\s+", s or "", maxsplit=1, flags=re.I)[0]
        return {_alnum(s), _alnum(primary)} - {""}

    return bool(credits(artist) & credits(got_artist))


def fetch_preview(artist: str, title: str) -> tuple[np.ndarray, dict] | None:
    """(mono float32 audio at 48 kHz, info) for the song's 30 s preview, cached."""
    key = f"{artist}|{title}".lower()
    base = os.path.join(CACHE, f"{zlib.crc32(key.encode('utf-8')):08x}")
    if os.path.exists(base + ".npy") and os.path.exists(base + ".json"):
        with open(base + ".json", encoding="utf-8") as f:
            info = json.load(f)
        if not info.get("ok") or _same_release(artist, title, info.get("artist"), info.get("title")):
            return (np.load(base + ".npy") if info.get("ok") else None), info
    # the song as released: not a live take, remix or cover the title doesn't ask for (Deezer's
    # first hit for "Rammstein Zeig dich" was "Zeig dich (Live in Mexico City)", and the album
    # recording was then rejected for not containing that preview)
    def pick(res):
        return [d for d in (res.get("data") or [])
                if _same_release(artist, title, (d.get("artist") or {}).get("name"), d.get("title"))]

    q = urllib.parse.quote(f'artist:"{artist}" track:"{title}"')
    data = pick(_get(f"https://api.deezer.com/search?q={q}"))
    if not data:                                     # looser search as a fallback
        data = pick(_get("https://api.deezer.com/search?q=" + urllib.parse.quote(f"{artist} {title}")))
    info = {"ok": False}
    audio = None
    if data:
        tr = _get(f"https://api.deezer.com/track/{data[0]['id']}")
        url = tr.get("preview")
        if url:
            raw = _get(url, binary=True)
            audio = decode_mp3(raw)
            info = dict(ok=audio is not None, deezer_id=tr["id"], title=tr.get("title"),
                        artist=(tr.get("artist") or {}).get("name"), duration=tr.get("duration"),
                        bpm=tr.get("bpm") or 0, gain=tr.get("gain"))
    os.makedirs(CACHE, exist_ok=True)
    if audio is not None:
        np.save(base + ".npy", audio.astype(np.float32))
    with open(base + ".json", "w", encoding="utf-8") as f:
        json.dump(info, f)
    return audio, info


def decode_mp3(raw: bytes) -> np.ndarray | None:
    try:
        import soundfile as sf
        x, sr = sf.read(io.BytesIO(raw), dtype="float32", always_2d=True)
    except Exception:
        try:
            import miniaudio
            d = miniaudio.decode(raw, output_format=miniaudio.SampleFormat.FLOAT32, nchannels=2)
            x = np.frombuffer(d.samples, np.float32).reshape(-1, 2)
            sr = d.sample_rate
        except Exception:
            return None
    x = x.mean(axis=1)
    if sr != SR:
        from scipy.signal import resample_poly
        g = math.gcd(SR, sr)
        x = resample_poly(x, SR // g, sr // g).astype(np.float32)
    return x


def analyse_preview(audio48: np.ndarray, info: dict, classifier=None) -> dict:
    """Run the live analyzer offline over the preview (same per-hop data as a learned
    song) plus the genre model. Returns {"song": PreviewSong, "genre": GenreResult|None, "bpm": float}."""
    from .learn import Recorder, analyze
    an = Analyzer(SR)
    rec = Recorder("preview", "preview", 0.0)
    an.recorder = rec
    hop = SR // 100
    for i in range(0, len(audio48) - hop, hop * 10):
        an.feed(audio48[i:i + hop * 10])
    res = analyze(rec, an.bass_idx, an.treble_idx, [])
    res["raw"] = (rec.ldb[:rec.n].astype(np.float32), rec.bdb[:rec.n].astype(np.float32))
    genre = None
    if classifier is not None and classifier.available:
        try:
            sr = getattr(classifier, "sample_rate", 16000)           # what the model wants: 16 kHz, CLAP 48 kHz
            wav = audio48
            if sr != 48000:
                from scipy.signal import resample_poly
                wav = resample_poly(audio48, sr, 48000).astype(np.float32)
            genre = classifier.interpret(classifier.predict(wav[-int(sr * classifier.window_seconds):]))
        except Exception:
            genre = None
    return dict(song=PreviewSong(res, info), genre=genre, bpm=res["meta"]["bpm"])


class PreviewSong(LearnedSong):
    """A 30 s learned fragment whose place in the song is found while it plays.
    Shares section and timing lookups with full learned songs once positioned."""

    def __init__(self, result: dict, info: dict):
        a, m = result["arrays"], result["meta"]
        self.info = info
        self.meta = dict(m, key="preview", title=info.get("title", ""), duration=info.get("duration", 0))
        self.bands, self.vol, self.flags, self.kstr, self.inten = a["bands"], a["vol"], a["flags"], a["kstr"], a["inten"]
        self.env = a["env"].astype(np.float32)
        self.tone, self.tclr = a.get("tone"), a.get("tclr")
        self.n = len(self.vol)
        self._beats, self._downbeats = a["beats"].astype(np.float64), a["downbeats"].astype(np.float64)
        self._drops = np.array(m["drops"], np.float64)
        self._accents = np.array(m.get("accents", []), np.float64)
        self.genre = None
        self.groups = {}
        self._raw = result.get("raw")
        self.landmark_info = []
        self.landmarks = self._landmarks()
        self.pos0 = None
        self.set_pos0(0.0)
        self.pos0 = None                                   # not placed in the song yet

    def _landmarks(self) -> np.ndarray:
        """Hops where the music clearly changes (unique moments, unlike repeating loops):
        the raw loudness or bass level jumps by >= 4 dB (a drop, a breakdown, a new part).
        Raw dB, not the auto-gained bands, so gain settling is not mistaken for a change."""
        if self._raw is None:
            return np.array([], int)
        ldb, bdb = (np.maximum(x, -90.0).astype(np.float64) for x in self._raw)
        w = HOP_RATE                                       # compare 1 s before vs 1 s after
        if len(ldb) < 3 * w:
            return np.array([], int)

        def jump(x):
            cs = np.concatenate([[0.0], np.cumsum(x)])
            t = np.arange(w, len(x) - w)
            return ((cs[t + w] - cs[t]) - (cs[t] - cs[t - w])) / w, t
        jl, t = jump(ldb)
        jb, _ = jump(bdb)
        nov = np.maximum(np.abs(jl), np.abs(jb))
        start = int(1.5 * HOP_RATE)                        # skip the first 1.5 s (decoder / warm-up)
        allp = [i for i in range(1, len(nov) - 1) if nov[i] >= 3.0 and nov[i] == nov[max(0, i - w):i + w].max()]

        def similar(i, j):                                 # same kind of change (channel, direction, size)?
            ci = 0 if abs(jl[i]) >= abs(jb[i]) else 1
            vi = jl[i] if ci == 0 else jb[i]
            vj = jl[j] if ci == 0 else jb[j]
            return np.sign(vi) == np.sign(vj) and 0.7 <= abs(vj) / max(abs(vi), 1e-6) <= 1.4

        # a landmark must be unique: a change that keeps repeating (a gated bass, a loop) is no landmark
        peaks = [int(t[i]) for i in allp
                 if t[i] >= start and nov[i] >= 4.0 and sum(similar(i, j) for j in allp if j != i) < 1]
        keep = []
        for pk in sorted(peaks, key=lambda k: -nov[k - w]):
            if all(abs(pk - q) >= 2 * w for q in keep):
                keep.append(pk)
        keep = sorted(keep[:4])
        # (channel 0 = loudness, 1 = bass, signed jump in dB) for live verification
        self.landmark_info = [(0, float(jl[k - w])) if abs(jl[k - w]) >= abs(jb[k - w]) else (1, float(jb[k - w]))
                              for k in keep]
        return np.array(keep, int)

    @property
    def placed(self) -> bool:
        return self.pos0 is not None

    def set_pos0(self, p: float):
        self.pos0 = p
        self.end = p + self.n / HOP_RATE
        self.beats = self._beats + p
        self.downbeats = self._downbeats + p
        self.drops = self._drops + p
        self.accents = self._accents + p
        # A featureless excerpt is usually the hook. Keep real changes in the
        # clip so a build can lead into the drop, including its countdown.
        self.sections = [(p + a, p + b, role) for a, b, role in self.meta.get("sections", [])]
        if not self.sections or all(role == "verse" for _, _, role in self.sections):
            self.sections = [(p, self.end, "chorus")]
        self.movements = []

    def covers(self, t: float) -> bool:
        return self.pos0 is not None and self.pos0 <= t < self.end - 0.05

    def peak_at(self, t: float):
        # A fragment cannot tell whether this is the song's final chorus.
        return 0, 0


class PreviewWorker(threading.Thread):
    """Fetch + analyse in the background; result handed to the engine via callback."""

    def __init__(self, key: str, artist: str, title: str, classifier, done_cb):
        super().__init__(daemon=True)
        self.key, self.artist, self.title = key, artist, title
        self.classifier, self.done_cb = classifier, done_cb

    def run(self):
        try:
            got = fetch_preview(self.artist, self.title)
            if not got or got[0] is None:
                self.done_cb(self.key, None)
                return
            audio, info = got
            self.done_cb(self.key, analyse_preview(audio, info, self.classifier))
        except Exception:
            self.done_cb(self.key, None)
