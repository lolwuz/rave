"""Full-song pre-learn: learn a new song from its whole recording while it starts playing.

When a song starts that RAVE has not learned (or only partly), the album version is
looked up on YouTube Music with yt-dlp, the audio is downloaded to a temporary
folder, decoded and run through exactly the same offline analysis as a song that
was heard in full. The audio is deleted right away; only the learned show is kept
(like any learned song). It is usually ready 15-25 s after the song starts, from
then on the song plays predictively, from the first play.

The right recording is made sure of in three ways:
  * YouTube Music "songs" results first (the official album audio), plain YouTube as backup;
  * the length must match the player's (or Deezer's) length within 3 s, and live /
    remix / cover / sped-up versions are skipped unless the title asks for them;
  * the Deezer 30 s preview (the official release) must be found inside the
    downloaded audio; when there is no preview, only an official album upload
    (YouTube Music song result, same length) is trusted.

Needs `yt-dlp[default]`, a JavaScript runtime for YouTube (Deno, `pip install deno`,
or Node.js) and `av` (PyAV) to decode. Opt-in: downloading from YouTube is against
YouTube's terms, so it is off by default (Settings > Pre-learn whole songs).
Only artist and title are sent.
"""
from __future__ import annotations

import json
import os
import re
import shutil
import tempfile
import threading
import time
import urllib.parse

import numpy as np

from .analysis import HOP_RATE

SR = 48000
BASE = os.path.join(os.environ.get("APPDATA", os.path.expanduser("~")), "WLEDAudio")
MISS_FILE = os.path.join(BASE, "fullsong_misses.json")
RETRY_DAYS = 14                     # a song not found is tried again after two weeks
MAX_SECONDS = 14 * 60               # the recorder holds 15 minutes
DUR_TOL = 3.0                       # seconds of length difference allowed
MATCH_R = 0.6                       # preview-in-full-song correlation needed

_one = threading.Semaphore(1)       # one download + analysis at a time
_miss_lock = threading.Lock()
_VERSION_WORDS = ("live", "remix", "cover", "karaoke", "instrumental", "acoustic", "sped up", "slowed",
                  "nightcore", "8d", "reverb", "edit", "version", "demo", "mashup", "piano", "reaction")


def available() -> tuple[bool, str]:
    """(usable, reason) - yt-dlp, a decoder and a JS runtime for YouTube."""
    try:
        import yt_dlp  # noqa: F401
    except Exception:
        return False, "needs yt-dlp (pip install \"yt-dlp[default]\")"
    try:
        import av  # noqa: F401
    except Exception:
        return False, "needs PyAV (pip install av)"
    if not (_deno() or shutil.which("node")):
        return False, "needs Deno (pip install deno) or Node.js for YouTube"
    return True, ""


def _deno() -> str | None:
    p = shutil.which("deno")
    if p:
        return p
    try:                                            # the `deno` pip package ships the binary
        import deno
        return deno.find_deno_bin()
    except Exception:
        return None


def _ydl_opts(**kw) -> dict:
    rt = {}
    d = _deno()
    if d:
        rt["deno"] = {"path": d}
    if shutil.which("node"):
        rt["node"] = {}
    o = dict(quiet=True, no_warnings=True, noprogress=True, noplaylist=True, js_runtimes=rt,
             socket_timeout=15, retries=2, logger=_Quiet())
    o.update(kw)
    return o


class _Quiet:
    def debug(self, msg):
        pass

    info = warning = debug

    def error(self, msg):
        pass


# ----------------------------------------------------------------------------- matching
def _norm(s: str) -> str:
    s = (s or "").lower()
    s = re.sub(r"\s+-\s+(\d{4}\s+)?(remaster(ed)?|mono|stereo|single|radio)\b.*$", "", s)
    s = re.sub(r"[\(\[][^\)\]]*(feat\.?|ft\.?|with|remaster|official|audio|video|lyric|hd|hq|explicit)[^\)\]]*[\)\]]",
               " ", s)
    s = re.sub(r"\b(feat\.?|ft\.?)\s.*$", "", s)
    s = re.sub(r"[^\w\s]", " ", s)
    return re.sub(r"\s+", " ", s).strip()


def _version_ok(want: str, got: str) -> bool:
    """No live / remix / cover / sped-up take unless the wanted title says so too."""
    w, g = f" {_norm(want)} ", f" {_norm(got)} "
    return not any(f" {v} " in g and f" {v} " not in w for v in _VERSION_WORDS)


def _title_ok(want: str, got: str) -> bool:
    w, g = _norm(want), _norm(got)
    return bool(w) and (w in g or g in w)


def _artist_ok(artist: str, info: dict) -> bool:
    a = _norm(artist.split(",")[0].split("&")[0])
    if not a:
        return True
    fields = [info.get("artist"), info.get("creator"), info.get("channel"), info.get("uploader"),
              info.get("title"), " ".join(info.get("artists") or [])]
    return any(a in _norm(f or "") or (_norm(f or "") and _norm(f) in a) for f in fields)


def _candidates(artist: str, title: str) -> list[tuple[str, bool]]:
    """[(video id, from the YouTube Music song results)], best first."""
    import yt_dlp
    out, seen, errors = [], set(), []
    q = urllib.parse.quote(f"{artist} {title}")
    try:
        with yt_dlp.YoutubeDL(_ydl_opts(extract_flat="in_playlist", skip_download=True, playlistend=6)) as y:
            r = y.extract_info(f"https://music.youtube.com/search?q={q}#songs", download=False)
        for e in list(r.get("entries") or [])[:6]:
            if e.get("id") and _title_ok(title, e.get("title", "")) and _version_ok(title, e.get("title", "")):
                out.append((e["id"], True))
                seen.add(e["id"])
    except Exception as e:
        errors.append(e)
    try:                                            # plain YouTube: official audio uploads and the like
        with yt_dlp.YoutubeDL(_ydl_opts(extract_flat="in_playlist", skip_download=True)) as y:
            r = y.extract_info(f"ytsearch6:{artist} - {title} audio", download=False)
        for e in list(r.get("entries") or []):
            t = e.get("title", "")
            if e.get("id") and e["id"] not in seen and _title_ok(title, t) and _version_ok(title, t):
                out.append((e["id"], False))
                seen.add(e["id"])
    except Exception as e:
        errors.append(e)
    if len(errors) == 2:                            # offline / YouTube changed: try again next time
        raise RuntimeError(f"YouTube search failed: {str(errors[-1])[:80]}")
    return out[:5]


def _decode(path: str) -> np.ndarray:
    import av
    parts = []
    with av.open(path) as c:
        rs = av.AudioResampler(format="flt", layout="mono", rate=SR)
        for fr in c.decode(audio=0):
            for o in rs.resample(fr):
                parts.append(o.to_ndarray().reshape(-1))
        for o in rs.resample(None):
            parts.append(o.to_ndarray().reshape(-1))
    x = np.concatenate(parts) if parts else np.zeros(0, np.float32)
    return np.clip(x, -1.0, 1.0).astype(np.float32)


def fetch_full(artist: str, title: str, duration: float, official: bool | None = None):
    """(mono float32 48 kHz audio, info) of the song's full recording, or (None, reason).
    official: True = only accept a YouTube Music album upload (no preview to check against).
    Raises when it failed for a passing reason (network, YouTube), so it is tried again."""
    import yt_dlp
    cands = _candidates(artist, title)
    if not cands:
        return None, "not found on YouTube"
    why, transient = "no upload with the right length", False
    for vid, music in cands:
        if official and not music:
            continue
        tmp = tempfile.mkdtemp(prefix="rave_full_")
        try:
            o = _ydl_opts(format="bestaudio[ext=m4a]/bestaudio", outtmpl=os.path.join(tmp, "a.%(ext)s"))
            with yt_dlp.YoutubeDL(o) as y:               # one session: check first, then download
                info = y.extract_info(f"https://www.youtube.com/watch?v={vid}", download=False)
                d = float(info.get("duration") or 0)
                if (d <= 0 or d > MAX_SECONDS or (duration > 0 and abs(d - duration) > DUR_TOL)
                        or not (_artist_ok(artist, info) and _version_ok(title, info.get("title", "")))):
                    continue
                y.process_ie_result(info, download=True)
            files = [f for f in os.listdir(tmp) if not f.endswith(".part")]
            if not files:
                why, transient = "download failed", True
                continue
            audio = _decode(os.path.join(tmp, files[0]))
        except Exception as e:
            why, transient = f"download failed: {str(e)[:80]}", True
            continue
        finally:
            shutil.rmtree(tmp, ignore_errors=True)    # the audio itself is never kept
        if len(audio) < SR * 20:
            continue
        return audio, dict(video_id=vid, music=music, yt_title=info.get("title"), yt_duration=d)
    if transient:
        raise RuntimeError(why)
    return None, why


# ----------------------------------------------------------------------------- analysis
def _run_analyzer(audio48: np.ndarray, key: str, title: str, duration: float, slow: bool = False):
    """Feed the audio through the live analyzer offline: a Recorder exactly like a heard song."""
    from .analysis import Analyzer
    from .learn import Recorder
    an = Analyzer(SR)
    rec = Recorder(key, title, 0.0, duration)
    an.recorder = rec
    step = (SR // HOP_RATE) * 10
    for k, i in enumerate(range(0, len(audio48) - step, step)):
        an.feed(audio48[i:i + step])
        if slow and k % 25 == 24:
            time.sleep(0.002)                         # let the light show's thread breathe
    return an, rec


def _env(rec) -> np.ndarray:
    n = rec.n
    return (0.5 * rec.flux[:n].astype(np.float32) + 0.5 * rec.fkick[:n].astype(np.float32)).astype(np.float64)


def preview_match(full_env: np.ndarray, preview48: np.ndarray) -> tuple[float, float]:
    """(correlation, seconds into the full song) of the Deezer preview inside the full recording."""
    from .learn import _match
    _, prec = _run_analyzer(preview48, "pv", "pv", 0.0)
    pe = _env(prec)[2 * HOP_RATE:]                    # skip the analyzer's warm-up
    if len(pe) < 10 * HOP_RATE or len(full_env) < len(pe):
        return 0.0, 0.0
    off, r = _match(full_env, pe)
    return r, off / HOP_RATE + 2.0


def _genre_checks(audio48: np.ndarray, classifier) -> list:
    """AI style checks spread over the whole song (what the live learner collects while listening)."""
    if classifier is None or not getattr(classifier, "available", False):
        return []
    from scipy.signal import resample_poly
    wav16 = resample_poly(audio48, 1, 3).astype(np.float32)
    win = int(16000 * classifier.window_seconds)
    out = []
    for a in range(int(16000 * 10), max(len(wav16) - win, 1), int(16000 * 25)):
        try:
            r = classifier.interpret(classifier.predict(wav16[a:a + win]))
            out.append((dict(r.scores), r.music_p, r.speech_p, r.energy, r.valence))
        except Exception:
            break
    return out


def learn_full(key: str, title: str, audio48: np.ndarray, duration: float, classifier=None,
               online: dict | None = None, preview48: np.ndarray | None = None, slow: bool = True):
    """Analyse the full recording like a heard song. Returns (result, reason): result is the
    analyze() dict (ready for save_song) or None when the recording is not the right one."""
    from .learn import analyze
    an, rec = _run_analyzer(audio48, key, title, duration or len(audio48) / SR, slow)
    if preview48 is not None and len(preview48) > SR * 12:
        r, at = preview_match(_env(rec), preview48)
        if r < MATCH_R:
            return None, f"the YouTube recording doesn't contain the official preview (match {r:.2f})"
    res = analyze(rec, an.bass_idx, an.treble_idx, _genre_checks(audio48, classifier), online)
    res["meta"]["source"] = "prelearn"
    return res, ""


# ----------------------------------------------------------------------------- misses
def _misses() -> dict:
    try:
        return json.load(open(MISS_FILE, encoding="utf-8"))
    except Exception:
        return {}


def recently_missed(key: str) -> bool:
    m = _misses().get(key)
    return bool(m) and time.time() - m.get("t", 0) < RETRY_DAYS * 86400


def _remember_miss(key: str, why: str):
    with _miss_lock:
        m = _misses()
        m[key] = dict(t=time.time(), why=why)
        os.makedirs(BASE, exist_ok=True)
        json.dump(m, open(MISS_FILE, "w", encoding="utf-8"), ensure_ascii=False)


# ----------------------------------------------------------------------------- worker
class FullSongWorker(threading.Thread):
    """Find, download, check and learn the full song in the background.
    done_cb(key, ok, message) is called from this thread when it's finished."""

    def __init__(self, key, artist, title, display_title, duration, classifier, online_fn, done_cb,
                 status_cb=None):
        super().__init__(daemon=True)
        self.key, self.artist, self.title, self.display = key, artist, title, display_title
        self.duration = float(duration or 0)
        self.classifier, self.online_fn = classifier, online_fn
        self.done_cb, self.status_cb = done_cb, status_cb or (lambda k, s: None)

    def run(self):
        with _one:
            try:
                ok, msg = self._work()
            except Exception as e:
                ok, msg = False, f"pre-learn failed: {str(e)[:100]}"
        self.done_cb(self.key, ok, msg)

    def _work(self):
        from .learn import save_song, song_file
        from .preview import fetch_preview
        self.status_cb(self.key, "fetching the whole song")
        preview, pinfo = None, {}
        try:
            got = fetch_preview(self.artist, self.title)
            if got:
                preview, pinfo = got
        except Exception:
            pass
        dur = self.duration or float((pinfo or {}).get("duration") or 0)
        audio, info = fetch_full(self.artist, self.title, dur, official=preview is None)
        if audio is None:
            _remember_miss(self.key, info)
            return False, f"no full song: {info}"
        self.status_cb(self.key, "learning the whole song")
        res, why = learn_full(self.key, self.display, audio, dur, self.classifier,
                              self.online_fn() if self.online_fn else None, preview)
        if res is None:
            _remember_miss(self.key, why)
            return False, f"no full song: {why}"
        res["meta"]["yt"] = info.get("video_id")
        if os.path.exists(song_file(self.key)):      # learned live meanwhile? keep the longer one
            from .learn import LearnedSong
            try:
                old = LearnedSong(song_file(self.key))
                if old.pos0 <= 1.0 and old.meta["seconds"] >= res["meta"]["seconds"] - 2:
                    return True, f"already learned: {self.display}"
            except Exception:
                pass
        save_song(res)
        return True, f"learned ahead: {self.display}"
