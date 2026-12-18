"""Full-song pre-learn: learn a new song from its whole recording while it starts playing.

When a song starts that RAVE has not learned (or only partly), the album version is
looked up on YouTube Music with yt-dlp, the audio is downloaded to a temporary
folder, decoded and run through exactly the same offline analysis as a song that
was heard in full. The audio is deleted right away; only the learned show is kept
(like any learned song). It is usually ready ~10 s after the song starts, from
then on the song plays predictively, from the first play.

The right recording is made sure of in three ways:
  * YouTube in a browser: the very video that is playing (same title, channel and length) is
    learned as it is - it IS what's playing, so no further checks;
  * YouTube Music "songs" results first (the official album audio), plain YouTube as backup;
  * the length must match the player's (or Deezer's) length within 3 s, and live /
    remix / cover / sped-up versions are skipped unless the title asks for them;
  * the Deezer 30 s preview (the official release) must be found inside the
    downloaded audio; when there is no preview, only an official album upload
    (YouTube Music song result, same length) is trusted.

The Windows app ships yt-dlp, Node.js and PyAV. Source runs can also use Deno.
Opt-in: downloading from YouTube is against
YouTube's terms, so it is off by default (Settings > Pre-learn whole songs).
Only artist and title are sent.

The whole job (search, download, decode, analysis, the AI style checks) runs in a separate,
low-priority Python process. In the app's own process it would share the GIL with the light
show: yt-dlp's parsing and the seconds of pure-Python analysis made the engine and the
visualizer miss frames, and loading the ONNX models there froze every thread for most of a
second. The app only keeps a thread that waits for the worker's messages.
"""
from __future__ import annotations

import importlib.util
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import urllib.parse

import numpy as np

from .analysis import HOP_RATE

SR = 48000
PREVIEW_WARMUP = 2 * HOP_RATE        # hops omitted from preview fingerprints
_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_BUNDLED_NODE = os.path.join(_ROOT, "node", "node.exe")
BASE = os.path.join(os.environ.get("APPDATA", os.path.expanduser("~")), "WLEDAudio")
MISS_FILE = os.path.join(BASE, "fullsong_misses.json")
RETRY_DAYS = 14                     # a song not found is tried again after two weeks
MISS_V = 2                          # misses from older searches (before video pages were understood) don't count
MAX_SECONDS = 14 * 60               # the recorder holds 15 minutes
DUR_TOL = 3.0                       # seconds of length difference allowed
MATCH_R = 0.62                      # preview-in-full-song correlation needed (blurred curves, see preview_match) ...
MATCH_NEAR, MATCH_OUT = 0.5, 0.2    # ... or this much, when the match stands out this far above every other place
#                                     in the recording. Measured on 26 songs (rock, punk, metal, EDM, hip-hop, pop,
#                                     psych): the right recording matched its preview at 0.74 to 0.99; a preview
#                                     against 702 other songs' recordings at most 0.50 (standing out at most 0.14);
#                                     live takes of the same song at 0.19 to 0.32 (one near-identical backing-track
#                                     show at 0.70).

_one = threading.Semaphore(1)       # one download + analysis at a time
_miss_lock = threading.Lock()
_VERSION_WORDS = ("live", "remix", "cover", "karaoke", "instrumental", "acoustic", "sped up", "slowed",
                  "nightcore", "8d", "reverb", "edit", "version", "demo", "mashup", "piano", "reaction")


_avail: tuple[float, tuple[bool, str]] | None = None


def available() -> tuple[bool, str]:
    """(usable, reason) - yt-dlp, a decoder and a JS runtime for YouTube.
    Cheap: finds the packages without importing them (yt-dlp alone takes ~0.6 s to import),
    and remembers the answer (a missing piece is looked for again after a minute)."""
    global _avail
    now = time.monotonic()
    if _avail is not None and (_avail[1][0] or now - _avail[0] < 60):
        return _avail[1]
    if importlib.util.find_spec("yt_dlp") is None:
        res = False, "needs yt-dlp (pip install \"yt-dlp[default]\")"
    elif importlib.util.find_spec("av") is None:
        res = False, "needs PyAV (pip install av)"
    elif not _js_runtimes():
        res = False, "needs Deno 2.3+ or Node.js 22+ for YouTube"
    else:
        res = True, ""
    if not res[0] and getattr(sys, "frozen", False):
        res = False, "is missing a component. Reinstall RAVE to restore it."
    _avail = (now, res)
    return res


_deno_path: list = []


def _deno() -> str | None:
    if _deno_path:
        return _deno_path[0]
    p = shutil.which("deno")
    if not p:
        try:                                        # the `deno` pip package ships the binary
            import deno
            p = deno.find_deno_bin()
        except Exception:
            p = None
    if p:
        _deno_path.append(p)
    return p


def _js_runtimes() -> dict:
    # The window and the worker must agree, even on a PC with no developer tools.
    if getattr(sys, "frozen", False) and os.path.isfile(_BUNDLED_NODE):
        return {"node": {"path": _BUNDLED_NODE}}
    rt = {}
    d = _deno()
    if d:
        rt["deno"] = {"path": d}
    node = shutil.which("node")
    if node:
        rt["node"] = {"path": node}
    return rt


def _ydl_opts(**kw) -> dict:
    o = dict(quiet=True, no_warnings=True, noprogress=True, noplaylist=True, js_runtimes=_js_runtimes(),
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
    # A result can include the channel or artist, but short titles such
    # as "Go" must not match part of an unrelated word like "Gone".
    return bool(w and g) and f" {w} " in f" {g} "


def _artist_ok(artist: str, info: dict) -> bool:
    a = _norm(artist.split(",")[0].split("&")[0])
    if not a:
        return True
    fields = [info.get("artist"), info.get("creator"), info.get("channel"), info.get("uploader"),
              info.get("title"), " ".join(info.get("artists") or [])]
    return any(a in _norm(f or "") or (_norm(f or "") and _norm(f) in a) for f in fields)


def _search(url: str, **kw) -> list[dict]:
    import yt_dlp
    with yt_dlp.YoutubeDL(_ydl_opts(extract_flat="in_playlist", skip_download=True, **kw)) as y:
        return list(y.extract_info(url, download=False).get("entries") or [])


def _same_video(video: tuple[str, str], duration: float, e: dict) -> bool:
    """Is this search result the video that is playing (YouTube in a browser)?
    Same title, same channel and, when duration is given, that length."""
    channel, vtitle = video
    if not _norm(vtitle) or _norm(e.get("title", "")) != _norm(vtitle):
        return False
    from .nowplaying import _alnum, _clean_channel
    # the browser may name the channel differently from the search ("ArtistVEVO" vs "Artist")
    c = _alnum(_clean_channel(channel or ""))
    got = _alnum(e.get("channel") or e.get("uploader") or "")
    if c and got and not (c in got or got in c):
        return False
    d = float(e.get("duration") or 0)
    return not (duration > 0 and d > 0 and abs(d - duration) > 2.0)


def _candidates(artist: str, title: str, video: tuple[str, str] | None = None,
                duration: float = 0.0) -> list[tuple[str, str, float]]:
    """[(video id, kind, length or 0 when the search doesn't say)], best first. kind: "exact" (the
    very video playing in the browser), "music" (YouTube Music song result) or "web" (plain
    YouTube). The searches run at the same time.
    video: (channel, video title) as the browser reports them, when a video page is playing."""
    from concurrent.futures import ThreadPoolExecutor
    q = urllib.parse.quote(f"{artist} {title}")
    searches = [("music", f"https://music.youtube.com/search?q={q}#songs"),
                ("web", f"ytsearch6:{artist} - {title} audio")]   # official audio uploads and the like
    if video:
        searches.insert(0, ("exact", f"ytsearch6:{video[0]} {video[1]}"))
    with ThreadPoolExecutor(len(searches)) as ex:
        jobs = [(kind, ex.submit(_search, url, playlistend=6)) for kind, url in searches]
    out, seen, errors, exact = [], set(), [], False
    for kind, job in jobs:
        try:
            entries = job.result()[:6]
        except Exception as e:
            errors.append(e)
            continue
        for e in entries:
            t = e.get("title", "")
            if not e.get("id") or e["id"] in seen:
                continue
            if kind == "exact":
                # the length the player reports is not to be trusted here: right after the title
                # changes a browser can still give the previous video's (or an advert's). So the
                # title and the channel decide; the length only picks between two such uploads.
                ok = _same_video(video, 0.0, e) and not exact
                if ok and not _same_video(video, duration, e):
                    later = [x for x in entries if x is not e and _same_video(video, duration, x)]
                    ok = not later
                exact = exact or ok
            else:
                ok = _title_ok(title, t) and _version_ok(title, t)
            if ok:
                out.append((e["id"], kind, float(e.get("duration") or 0)))
                seen.add(e["id"])
    if len(errors) == len(searches):                # offline / YouTube changed: try again next time
        raise RuntimeError(f"YouTube search failed: {str(errors[-1])[:80]}")
    out.sort(key=lambda c: c[1] != "exact")         # stable: the playing video first, the rest in order
    return out[:6]


# YouTube clients to fetch a video with, in order. The default ones (TV first) make yt-dlp wait
# out a pre-roll ad (~7 s) before the audio may be downloaded; the visionOS client has none. When
# it can't give the audio (some videos answer 403), the default clients still can.
_CLIENTS = (["visionos"], None)


def _download(vid: str, folder: str, check) -> tuple[dict | None, str]:
    """Download the audio of one video into folder: (info, "") when check(info) accepted it,
    (None, "") when it didn't, raises when no client could download it."""
    import yt_dlp
    err = None
    for clients in _CLIENTS:
        ea = {"youtube": {"player_client": clients}} if clients else {}
        o = _ydl_opts(format="bestaudio[ext=m4a]/bestaudio", outtmpl=os.path.join(folder, "a.%(ext)s"),
                      extractor_args=ea)
        try:
            with yt_dlp.YoutubeDL(o) as y:               # one session: check first, then download
                info = y.extract_info(f"https://www.youtube.com/watch?v={vid}", download=False)
                if not check(info):
                    return None, ""
                y.process_ie_result(info, download=True)
            if any(not f.endswith(".part") for f in os.listdir(folder)):
                return info, ""
            err = RuntimeError("no file")
        except Exception as e:
            err = e
        for f in os.listdir(folder):                    # a broken attempt: start clean
            try:
                os.remove(os.path.join(folder, f))
            except OSError:
                pass
    raise RuntimeError(str(err)[:80])


def _decode(path: str, max_seconds=None, *, prefix_seconds=None) -> np.ndarray:
    import av
    parts = []
    count = 0
    with av.open(path) as c:
        rs = av.AudioResampler(format="flt", layout="mono", rate=SR)
        for fr in c.decode(audio=0):
            for o in rs.resample(fr):
                count += o.samples
                if max_seconds and count > max_seconds * SR:
                    raise ValueError(f"Choose a song up to {max_seconds // 60} minutes long.")
                parts.append(o.to_ndarray().reshape(-1))
            if prefix_seconds and count >= prefix_seconds * SR:
                break
        for o in rs.resample(None):
            parts.append(o.to_ndarray().reshape(-1))
    x = np.concatenate(parts) if parts else np.zeros(0, np.float32)
    if prefix_seconds:
        x = x[:round(prefix_seconds * SR)]
    return np.clip(x, -1.0, 1.0).astype(np.float32)


def fetch_full(artist: str, title: str, duration: float, official: bool | None = None, cands=None):
    """(mono float32 48 kHz audio, info) of the song's full recording, or (None, reason).
    official: True = only accept a YouTube Music album upload or the very video playing
    (no preview to check against).
    cands: the _candidates() answer when it was already looked up.
    info["exact"]: it is the video that is playing in the browser.
    Raises when it failed for a passing reason (network, YouTube), so it is tried again."""
    if cands is None:
        cands = _candidates(artist, title)
    if not cands:
        return None, "not found on YouTube"

    def length_ok(info):
        d = float(info.get("duration") or 0)
        return 0 < d <= MAX_SECONDS and not (duration > 0 and abs(d - duration) > DUR_TOL)

    def check(info):
        return length_ok(info) and _artist_ok(artist, info) and _version_ok(title, info.get("title", ""))
    why, transient = "no upload with the right length", False
    for vid, kind, dur in cands:
        if official and kind == "web":
            continue
        if kind != "exact" and dur > 0 and duration > 0 and abs(dur - duration) > DUR_TOL + 1:
            continue                                  # the search already tells the length
        tmp = tempfile.mkdtemp(prefix="rave_full_")
        try:
            # the video that is playing is what to learn, whatever its title says (live, remix)
            # (nor does its length have to be what the player said: see _candidates)
            info, _ = _download(vid, tmp, (lambda i: 0 < float(i.get("duration") or 0) <= MAX_SECONDS)
                                if kind == "exact" else check)
            if info is None:
                continue
            files = [f for f in os.listdir(tmp) if not f.endswith(".part")]
            audio = _decode(os.path.join(tmp, files[0]))
        except Exception as e:
            why, transient = f"download failed: {str(e)[:80]}", True
            continue
        finally:
            shutil.rmtree(tmp, ignore_errors=True)    # the audio itself is never kept
        if len(audio) < SR * 20:
            continue
        return audio, dict(video_id=vid, music=kind == "music", exact=kind == "exact", yt_title=info.get("title"),
                           yt_duration=float(info.get("duration") or 0))
    if transient:
        raise RuntimeError(why)
    return None, why


# ----------------------------------------------------------------------------- analysis
def _run_analyzer(audio48: np.ndarray, key: str, title: str, duration: float):
    """Feed the audio through the live analyzer offline: a Recorder exactly like a heard song."""
    from .analysis import Analyzer
    from .learn import Recorder
    an = Analyzer(SR)
    rec = Recorder(key, title, 0.0, duration)
    an.recorder = rec
    step = (SR // HOP_RATE) * 10
    for i in range(0, len(audio48), step):
        an.feed(audio48[i:i + step])
    return an, rec


def _env(rec) -> np.ndarray:
    n = rec.n
    return (0.5 * rec.flux[:n].astype(np.float32) + 0.5 * rec.fkick[:n].astype(np.float32)).astype(np.float64)


def preview_env(preview48: np.ndarray) -> np.ndarray:
    """The Deezer preview's onset curve, to look for inside the full recording."""
    _, prec = _run_analyzer(preview48, "pv", "pv", 0.0)
    return _env(prec)[PREVIEW_WARMUP:]


def preview_match(full_env: np.ndarray, preview48: np.ndarray | None = None,
                  pe: np.ndarray | None = None, *, skipped_hops: int = PREVIEW_WARMUP) -> tuple[float, float, float]:
    """Return correlation, clip start in capture seconds, and match distinctness.
    Distinctness is the correlation at the best place minus that of
    nearly every other place (more than two seconds away) in the recording.
    Supply pe to reuse preview_env(). For an untrimmed map window set skipped_hops=0.
    Both curves are blurred first (learn._smooth): the preview's 10 ms analysis frames fall
    anywhere against the recording's, and the raw curves of the very same audio then match
    anywhere from 0.6 to 0.99 depending on that offset alone."""
    from .learn import _ncc, _smooth
    if pe is None:
        pe = preview_env(preview48)
        skipped_hops = PREVIEW_WARMUP
    if len(pe) < 10 * HOP_RATE or len(full_env) < len(pe):
        return 0.0, 0.0, 0.0
    c = _ncc(_smooth(full_env), _smooth(pe))
    if not len(c):
        return 0.0, 0.0, 0.0
    off = int(np.argmax(c))
    r = float(c[off])
    rest = c[np.abs(np.arange(len(c)) - off) > 2 * HOP_RATE]
    out = r - float(np.percentile(rest, 99.9)) if len(rest) > 10 * HOP_RATE else 0.0
    # The first matched hop is already inside the clip after warm-up.
    return r, (off - skipped_hops) / HOP_RATE, out


def preview_ok(r: float, out: float) -> bool:
    """Does the recording contain the preview? A clear match, or a fair one in one clear place."""
    return r >= MATCH_R or (r >= MATCH_NEAR and out >= MATCH_OUT)


def _genre_checks(audio48: np.ndarray, classifier) -> list:
    """AI style checks spread over the whole song (what the live learner collects while listening)."""
    if classifier is None or not getattr(classifier, "available", False):
        return []
    sr = getattr(classifier, "sample_rate", 16000)                   # what the model wants: 16 kHz, CLAP 48 kHz
    wav = audio48
    if sr != 48000:
        from scipy.signal import resample_poly
        wav = resample_poly(audio48, sr, 48000).astype(np.float32)
    win = int(sr * classifier.window_seconds)
    out = []
    for a in range(sr * 10, max(len(wav) - win, 1), sr * 25):
        try:
            r = classifier.interpret(classifier.predict(wav[a:a + win]))
            out.append((dict(r.scores), r.music_p, r.speech_p, r.energy, r.valence))
        except Exception:
            break
    return out


def learn_full(key: str, title: str, audio48: np.ndarray, duration: float, classifier=None,
               online: dict | None = None, preview48: np.ndarray | None = None,
               preview_pe: np.ndarray | None = None):
    """Analyse the full recording like a heard song. Returns (result, reason): result is the
    analyze() dict (ready for save_song) or None when the recording is not the right one.
    preview_pe: preview_env() of the preview, when it was worked out already.
    The AI style checks (the model runs outside the GIL) go along with the analyzer replay."""
    from concurrent.futures import ThreadPoolExecutor
    from .learn import analyze
    with ThreadPoolExecutor(1) as ex:
        checks = ex.submit(_genre_checks, audio48, classifier)
        an, rec = _run_analyzer(audio48, key, title, duration or len(audio48) / SR)
        if preview_pe is not None or (preview48 is not None and len(preview48) > SR * 12):
            r, at, out = preview_match(_env(rec), preview48, preview_pe)
            if not preview_ok(r, out):
                return None, (f"the YouTube recording doesn't contain the official preview "
                              f"(match {r:.2f}, stands out {out:.2f})")
        genre_results = checks.result()
    res = analyze(rec, an.bass_idx, an.treble_idx, genre_results, online)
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
    return bool(m) and m.get("v", 1) >= MISS_V and time.time() - m.get("t", 0) < RETRY_DAYS * 86400


def _remember_miss(key: str, why: str):
    with _miss_lock:
        m = _misses()
        m[key] = dict(t=time.time(), why=why, v=MISS_V)
        os.makedirs(BASE, exist_ok=True)
        json.dump(m, open(MISS_FILE, "w", encoding="utf-8"), ensure_ascii=False)


# ----------------------------------------------------------------------------- the job
def _upgrade_hooks(song, audio, status, leads):
    """Keep the original song clock. A matching title alone isn't enough."""
    from .hook_audio import aligned_audio
    from .song_data import add_melody
    status("checking the recording against the song map")
    aligned = aligned_audio(song, audio)
    if aligned is None:
        return False, "recording didn't match the learned song"
    status("learning vocal and instrumental hooks")
    callback = (lambda notes: leads(song.meta["learned_at"], notes)) if leads else None
    if not add_melody(song, aligned, SR, callback):
        return False, "using the existing Play Along map"
    return True, "Play Along hooks ready"


def prelearn_hooks(key, learned_at, artist, title, duration, status, leads=None, video=None):
    """A previous pre-learn kept the map but discarded the temporary audio.
    Retrieve it once for a missing pitch track, without rerunning the show.
    """
    from .learn import LearnedSong, song_file
    from .song_data import needs_melody
    song = LearnedSong(song_file(key))
    meta = song.meta
    if (meta.get("key") != key or meta.get("learned_at") != learned_at or meta.get("source") == "file"
            or meta["seconds"] > MAX_SECONDS + 2 or not needs_melody(meta)):
        return False, "no hook update needed"
    saved = meta.get("yt") or ""
    if re.fullmatch(r"[a-zA-Z0-9_-]{11}", saved):
        candidates = [(saved, "exact", duration)]
    elif artist and title:
        candidates = _candidates(artist, title, video, duration)
    else:
        return False, "missing artist or title"
    status("fetching the song for Play Along")
    audio, info = fetch_full(artist, title, duration, cands=candidates)
    if audio is None:
        return False, f"no full song: {info}"
    return _upgrade_hooks(song, audio, status, leads)


def prelearn(key, artist, title, display, duration, status, online_fn, classifier_fn, video=None, mapped=None,
             leads=None):
    """Find, download, check and learn the full song; save it like a heard song.
    video: (channel, video title) when a video page plays it (YouTube in a browser): that very
    video is looked for first, and learned without the preview check (it IS what's playing).
    Returns (ok, message). Runs in the worker process (see FullSongWorker)."""
    from concurrent.futures import ThreadPoolExecutor
    from .learn import save_song, song_file
    from .preview import fetch_preview
    status("fetching the whole song")
    # what doesn't wait for anything starts at once and overlaps the network: the YouTube
    # searches, the style model (loading it takes most of a second) and, once the Deezer
    # preview is in, its onset curve (the analyzer replay over 30 s)
    ex = ThreadPoolExecutor(3)
    try:
        cands = ex.submit(_candidates, artist, title, video, float(duration or 0))
        clf = ex.submit(classifier_fn)
        preview, pinfo, pe = None, {}, None
        try:
            got = fetch_preview(artist, title)
            if got:
                preview, pinfo = got
        except Exception:
            pass
        if preview is not None and len(preview) > SR * 12:
            pe = ex.submit(preview_env, preview)
        dur = float(duration or 0) or float((pinfo or {}).get("duration") or 0)
        audio, info = fetch_full(artist, title, dur, official=preview is None, cands=cands.result())
        if audio is None:
            _remember_miss(key, info)
            return False, f"no full song: {info}"
        status("learning the whole song")
        if info.get("exact"):                       # the playing video itself: nothing to check
            preview, pe = None, None
            dur = float(info.get("yt_duration") or 0) or dur
        res, why = learn_full(key, display, audio, dur, clf.result(), online_fn(), preview,
                              pe.result() if pe is not None else None)
    finally:
        ex.shutdown(wait=False)
    if res is None:
        _remember_miss(key, why)
        return False, f"no full song: {why}"
    res["meta"]["yt"] = info.get("video_id")
    if os.path.exists(song_file(key)):              # learned live meanwhile? keep the longer one
        from .learn import LearnedSong
        try:
            old = LearnedSong(song_file(key))
        except Exception:
            old = None
        if old is not None and old.pos0 <= 1.0 and old.meta["seconds"] >= res["meta"]["seconds"] - 2:
            from .song_data import needs_melody
            if old.meta.get("key") == key and needs_melody(old.meta):
                if mapped:
                    mapped()
                _upgrade_hooks(old, audio, status, leads)
            return True, f"already learned: {display}"
    save_song(res)
    if mapped:
        mapped()
    # The show has its grid already. Study the temporary audio in the child
    # while it is still available, without retaining any downloadable stems.
    from .song_data import study
    callback = (lambda notes: leads(res["meta"]["learned_at"], notes)) if leads else None
    study(audio, SR, res, on_leads=callback)
    return True, f"learned ahead: {display}"


# ----------------------------------------------------------------------------- worker process
_CHILD = "import sys; sys.path.insert(0, sys.argv[1]); from wled_audio.fullsong import _child; _child()"
_procs: dict = {}                    # running worker process -> song key
_latest = [""]                      # the newest song asked for: older jobs give way to it


def _child():
    """Worker process: one job from stdin (JSON lines), messages back on stdout.
    The parent closing stdin (RAVE quit or crashed) ends the process."""
    import queue
    # Move the message pipes off the standard handles (private, non-inheritable copies) and
    # point stdin/stdout at NUL: stray prints can't corrupt the messages, and the processes
    # yt-dlp starts (Node.js or Deno) don't inherit a pipe that a thread here is blocked reading - on
    # Windows that makes their start hang.
    inp = os.fdopen(os.dup(0), "r", encoding="utf-8")
    out = os.fdopen(os.dup(1), "w", encoding="utf-8")
    os.dup2(os.open(os.devnull, os.O_RDONLY), 0)
    os.dup2(os.open(os.devnull, os.O_WRONLY), 1)
    if sys.platform == "win32":
        import ctypes
        import msvcrt
        k32 = ctypes.windll.kernel32
        k32.SetStdHandle(-10, msvcrt.get_osfhandle(0))
        k32.SetStdHandle(-11, msvcrt.get_osfhandle(1))
    sys.stdin, sys.stdout = open(os.devnull), open(os.devnull, "w")
    lock = threading.Lock()

    def send(**m):
        with lock:
            out.write(json.dumps(m) + "\n")
            out.flush()

    replies: queue.Queue = queue.Queue()
    first = inp.readline()
    if not first.strip():                    # parent gone before sending a job: nothing to do
        return
    job = json.loads(first)
    if job.get("selftest"):
        # Offline packaging check. Run before the EOF watcher as the test closes stdin.
        try:
            import av
            import yt_dlp
            from yt_dlp_ejs.yt import solver
            with yt_dlp.YoutubeDL(_ydl_opts()) as ydl:
                info = ydl._js_runtimes["node"].info
                if not info or not info.supported or info.path != _BUNDLED_NODE:
                    raise RuntimeError("yt-dlp could not start the bundled Node.js")
                if not solver.core() or not solver.lib():
                    raise RuntimeError("Missing yt-dlp JavaScript files")
            send(ok=True, msg=info.version)
        except Exception as exc:
            send(ok=False, msg=str(exc))
        out.close()
        return

    def read():
        for line in inp:
            replies.put(json.loads(line))
        os._exit(0)                                        # parent gone: stop right away
    threading.Thread(target=read, daemon=True).start()

    def online():
        send(op="online")
        try:
            return replies.get(timeout=10).get("online")
        except Exception:
            return None

    def classifier():
        kind = job.get("genre_model")
        if not kind:
            return None
        from .genre import GenreClassifier
        c = GenreClassifier(kind)
        return c if c.load(kind) else None

    def leads(learned_at, notes):
        send(op="leads", learned_at=learned_at, notes=notes)

    def status(text):
        send(op="status", text=text)

    try:
        if job.get("hooks_at") is not None:
            ok, msg = prelearn_hooks(job["key"], job["hooks_at"], job["artist"], job["title"],
                                     job["duration"], status, leads, job.get("video"))
        else:
            ok, msg = prelearn(job["key"], job["artist"], job["title"], job["display"], job["duration"],
                               status, online, classifier, job.get("video"),
                               mapped=lambda: send(op="mapped"), leads=leads if job.get("send_leads") else None)
    except Exception as e:
        ok, msg = False, f"pre-learn failed: {str(e)[:100]}"
    send(op="done", ok=ok, msg=msg)
    out.close()
    os._exit(0)                                            # don't wait for library threads


def stop_all():
    """End running workers (RAVE quits)."""
    for p in list(_procs):
        try:
            p.kill()
        except Exception:
            pass


class FullSongWorker(threading.Thread):
    """Runs the pre-learn of one song in a worker process and relays its messages.
    done_cb(key, ok, message) is called from this thread when it's finished; status_cb(key, text)
    while it works. classifier: the app's GenreClassifier, only its model choice is used."""

    def __init__(self, key, artist, title, display_title, duration, classifier, online_fn, done_cb,
                 status_cb=None, video=None, *, hooks_at=None, leads_cb=None, background=False):
        super().__init__(daemon=True)
        self.key, self.artist, self.title, self.display = key, artist, title, display_title
        self.video = list(video) if video else None   # (channel, video title) of a video page
        self.duration = float(duration or 0)
        self.genre_model = getattr(classifier, "kind", None) if getattr(classifier, "available", False) else None
        self.online_fn = online_fn
        self.done_cb, self.status_cb = done_cb, status_cb or (lambda k, s: None)
        self.hooks_at, self.leads_cb = hooks_at, leads_cb
        self.background = background

    def run(self):
        ok, why = available()
        if not ok:
            self.done_cb(self.key, False, f"whole-song pre-learn {why}")
            return
        if not self.background and recently_missed(self.key):
            self.done_cb(self.key, False, "")
            return
        # the song changed while an older one was still being fetched / learned (skipping
        # through a playlist): that job stops, so this one doesn't wait behind it. The skipped
        # song is simply tried again the next time it plays.
        # A manual preparation from Song Data waits for the current song.
        if not self.background:
            _latest[0] = self.key
            for p, k in list(_procs.items()):
                if k != self.key:
                    try:
                        p.kill()
                    except Exception:
                        pass
        self.status_cb(self.key, "fetching the whole song")
        with _one:
            if not self.background and _latest[0] != self.key:  # skipped while it waited
                ok, msg = False, ""
            else:
                try:
                    ok, msg = self._run_process()
                except Exception as e:
                    ok, msg = False, f"pre-learn failed: {str(e)[:100]}"
        if not getattr(self, "_mapped", False):
            self.done_cb(self.key, ok, msg)

    def _run_process(self):
        flags = 0
        if sys.platform == "win32":                  # no console window; leave the CPU to the show
            flags = subprocess.CREATE_NO_WINDOW | subprocess.BELOW_NORMAL_PRIORITY_CLASS
        err = tempfile.TemporaryFile()
        # packaged RAVE.exe has no Python to run "-c" with: it starts itself in worker mode
        cmd = [sys.executable, "--fullsong-child"] if getattr(sys, "frozen", False) \
            else [sys.executable, "-c", _CHILD, _ROOT]
        p = subprocess.Popen(cmd, stdin=subprocess.PIPE,
                             stdout=subprocess.PIPE, stderr=err, creationflags=flags,
                             cwd=_ROOT, text=True, encoding="utf-8")
        _procs[p] = self.key
        try:
            job = dict(key=self.key, artist=self.artist, title=self.title, display=self.display,
                       duration=self.duration, genre_model=self.genre_model, video=self.video,
                       hooks_at=self.hooks_at, send_leads=self.leads_cb is not None)
            p.stdin.write(json.dumps(job) + "\n")
            p.stdin.flush()
            for line in p.stdout:
                m = json.loads(line)
                op = m.get("op")
                if op == "status":
                    self.status_cb(self.key, m["text"])
                elif op == "mapped":
                    self._mapped = True
                    self.done_cb(self.key, True, "")
                elif op == "leads" and self.leads_cb:
                    self.leads_cb(self.key, m["learned_at"], m["notes"])
                elif op == "online":
                    online = None
                    try:
                        online = self.online_fn() if self.online_fn else None
                    except Exception:
                        pass
                    p.stdin.write(json.dumps(dict(online=online)) + "\n")
                    p.stdin.flush()
                elif op == "done":
                    return bool(m["ok"]), m["msg"]
            p.wait(5)
            err.seek(0)
            tail = err.read().decode("utf-8", "replace").strip().splitlines()[-1:] or [f"exit code {p.returncode}"]
            return False, f"pre-learn failed: {tail[0][:100]}"
        finally:
            _procs.pop(p, None)
            try:
                p.stdin.close()                       # the worker ends itself on EOF
                p.wait(5)
            except Exception:
                p.kill()
            err.close()
