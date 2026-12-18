"""Resume a verified YouTube backfill of RAVE Song data. No audio is retained."""
from __future__ import annotations

import argparse
import csv
import json
import multiprocessing as mp
import os
import re
import shutil
import sys
import tempfile
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from wled_audio import fullsong, learn, song_data, song_models

SR = fullsong.SR
LIB = Path(learn.SONG_DIR)
REPORT = LIB.parent / "reanalysis"
FETCH_LOCK = None


def initialize(lock):
    global FETCH_LOCK
    FETCH_LOCK = lock
    import torch

    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)


def inventory():
    for path in LIB.glob("????????.npz"):
        with np.load(path, allow_pickle=False) as z:
            meta = json.loads(str(z["meta"]))
        if Path(learn.song_file(meta["key"])) != path:
            raise ValueError(f"Unexpected map identity in {path.name}")
        yield meta


def signature(path):
    try:
        s = path.stat()
        return s.st_size, s.st_mtime_ns
    except FileNotFoundError:
        return None


def alignment(stored, downloaded):
    """Match several map windows to the download. Positive offset trims the download."""
    seconds = len(stored) / 100
    size = int(min(2000, (len(stored) - 300) // 3))
    if size < 1000:
        return None
    checks = []
    for i in np.linspace(200, len(stored) - size - 100, 5).astype(int):
        r, at, margin = fullsong.preview_match(downloaded, pe=stored[i:i+size], skipped_hops=0)
        offset = round(float(at - i / 100), 3)
        if fullsong.preview_ok(r, margin):
            checks.append((offset, float(r), int(i)))
    if len(checks) < 3:
        return None
    group = max(([v for v in checks if abs(v[0]-x[0]) <= .15] for x in checks), key=len)
    if len(group) < 3 or group[-1][2] - group[0][2] < .35 * len(stored):
        return None
    offset = round(float(np.median([x[0] for x in group])), 3)
    if offset < -2 or offset + seconds > len(downloaded) / 100 + 2:
        return None
    return dict(offset=offset, matches=len(group), correlation=round(float(np.median(
        [x[1] for x in group])), 4))


def verify(audio, meta, stored, exact):
    # Check the expected timeline first for known IDs. Use the full search
    # for live recordings and for downloads with a changed introduction.
    duration = meta["seconds"]
    if exact and abs(len(audio) / SR - duration) < 1:
        correlations = []
        for pos in (.15, .48, .80):
            i = int((duration - 14) * pos * 100)
            chunk = audio[i*480:(i+1400)*480]
            probe = fullsong.preview_env(chunk)
            start = i + fullsong.PREVIEW_WARMUP
            expected = stored[start:start + len(probe)]
            if len(expected) != len(probe):
                break
            c = learn._ncc(learn._smooth(expected), learn._smooth(probe))
            if len(c) and c[0] >= .78:
                correlations.append(float(c[0]))
        if len(correlations) >= 2:
            return dict(offset=0., matches=len(correlations),
                        correlation=round(float(np.median(correlations)), 4))
    _, rec = fullsong._run_analyzer(audio, meta["key"], meta["title"], len(audio) / SR)
    return alignment(stored, fullsong._env(rec))


def fit_audio(audio, offset, seconds):
    target = round(seconds * SR)
    start = round(offset * SR)
    if start < 0:
        audio = np.pad(audio, (-start, 0))
    else:
        audio = audio[start:]
    if len(audio) < target:
        return np.pad(audio, (0, target - len(audio)))
    return audio[:target]


def recovery_candidates(artist, title, seconds):
    """Broaden an unsuccessful search without accepting a title-only match."""
    channel = artist.removesuffix(" - Topic")
    track = re.sub(r"\s+-\s+(Video|Edit|Remastered(?: \d+)?)$", "", title, flags=re.I)
    if not fullsong._norm(track):
        return []
    entries = fullsong._search(f"ytsearch10:{channel} {track}", playlistend=10)
    result = []
    for entry in entries:
        vid = entry.get("id", "")
        duration = float(entry.get("duration") or 0)
        if not re.fullmatch(r"[a-zA-Z0-9_-]{11}", vid):
            continue
        if duration and (duration + 3 < seconds or duration > 3600):
            continue
        if fullsong._title_ok(track, entry.get("title", "")) and fullsong._artist_ok(channel, entry):
            result.append(vid)
    return list(dict.fromkeys(result))[:4]


def recover(meta, stored, update, artist, title):
    with FETCH_LOCK:
        candidates = recovery_candidates(artist, title, meta["seconds"])
    reason = "No matching upload covering the capture"
    for vid in candidates:
        update("Checking alternate upload", video=vid)
        try:
            with tempfile.TemporaryDirectory(prefix="rave_recheck_") as folder:
                with FETCH_LOCK:
                    info, _ = fullsong._download(vid, folder, lambda i: (
                        i.get("id") == vid and not i.get("is_live") and
                        meta["seconds"] - 3 <= float(i.get("duration") or 0) <= 3600))
                if not info:
                    continue
                path = next(p for p in Path(folder).iterdir() if p.suffix != ".part")
                # The recorder holds at most 15 minutes. A long source can
                # still match a short capture near its beginning.
                audio = fullsong._decode(str(path), prefix_seconds=max(900, meta["seconds"] + 30))
            match = verify(audio, meta, stored, False)
            if match:
                match["video"] = vid
                return fit_audio(audio, match["offset"], meta["seconds"]), match
            reason = "Alternate audio did not align with map"
            del audio
        except Exception as exc:
            reason = str(exc)[:160]
    return None, reason


def fetch(meta, stored, update, recovery=False):
    artist, sep, title = meta["title"].partition(" – ")
    if not sep:
        artist, title = "", artist
    video = meta.get("yt")
    duration = float(meta.get("duration") or 0)
    if meta.get("source") == "file":
        return None, "Local import requires its original file"
    if not video and (not artist or not title):
        return None, "No artist and song title for a safe search"
    if recovery and artist and title:
        return recover(meta, stored, update, artist, title)
    if meta["seconds"] > fullsong.MAX_SECONDS + 2:
        return None, "Capture exceeds RAVE's YouTube length limit"
    tried, reasons = set(), []
    for known in (True, False):
        if known:
            candidates = [(video, "exact", duration)] if video else []
        elif not artist or not title:
            continue
        else:
            update("Searching")
            with FETCH_LOCK:
                candidates = fullsong._candidates(artist, title, video=(artist, title), duration=duration)
        for vid, kind, length in candidates:
            if vid in tried or not re.fullmatch(r"[a-zA-Z0-9_-]{11}", vid):
                continue
            if length and (length > fullsong.MAX_SECONDS or length + 3 < meta["seconds"]) and not known:
                continue
            tried.add(vid)
            update("Downloading", video=vid)
            try:
                with FETCH_LOCK:
                    audio, info = fullsong.fetch_full(artist, title, 0, cands=[(vid, kind, length)])
            except Exception as exc:
                reasons.append(str(exc)[:140])
                continue
            if audio is None or info["video_id"] != vid:
                reasons.append("No eligible download")
                continue
            update("Matching audio", video=vid)
            match = verify(audio, meta, stored, known)
            if match:
                match["video"] = vid
                return fit_audio(audio, match["offset"], meta["seconds"]), match
            del audio
            reasons.append("Audio did not align with map")
    return None, "; ".join(dict.fromkeys(reasons))[:240] or "No suitable YouTube candidate"


def publish(meta, data, match, original):
    """Never overwrite a map, a concurrent study, imported lyrics or stem files."""
    key = meta["key"]
    files = [song_data.path_for(key, ext) for ext in (".analysis.json", ".ready.json")]
    if not song_data._current(meta) or [signature(p) for p in files] != original:
        raise RuntimeError("Map or analysis changed during the job")
    for path in files:
        if path.is_file():
            backup = REPORT / "previous" / path.name
            backup.parent.mkdir(exist_ok=True)
            if not backup.exists():
                shutil.copy2(path, backup)
    data["youtube_backfill"] = match
    data["saved_stems"] = all(song_data.stem_path(meta, n).is_file() for n in song_data.STEMS)
    marker = dict(version=song_data.VERSION, learned_at=meta.get("learned_at"), models=song_models.available(),
                  melody="melody" in data, melody_version=song_data.MELODY_VERSION)
    song_data._write(files[0], data)
    check = song_data._read(files[0])
    if check.get("key") != key or check.get("youtube_backfill") != match or not check.get("complete"):
        raise RuntimeError("Failed to verify saved analysis")
    song_data._write(files[1], marker)
    if song_data.needs_study(meta, False):
        raise RuntimeError("Completion marker failed validation")


def repair_source(meta):
    """Only incomplete player maps with a local preview and independent duration."""
    from wled_audio import preview
    from wled_audio.nowplaying import song_identity
    import zlib

    duration = float(meta.get("duration") or 0)
    if meta.get("source") or not 0 < duration <= fullsong.MAX_SECONDS:
        return None
    if abs(meta["seconds"] - duration) <= fullsong.DUR_TOL:
        return None
    artist, sep, title = meta["title"].partition(" – ")
    if not sep or not artist:
        return None
    # Match the Turkish spelling of Altın / Altin as well.
    def fold(s):
        return (s or "").casefold().replace("ı", "i")

    # A release suffix like " - Edit" can look like a channel/title pair.
    for a, t in dict.fromkeys([(artist, title), song_identity(artist, title)[:2]]):
        digest = zlib.crc32(f"{a}|{t}".lower().encode())
        path = Path(preview.CACHE) / f"{digest:08x}.npy"
        info = song_data._read(path.with_suffix(".json"))
        if not path.is_file() or not info.get("ok"):
            continue
        if not preview._same_release(fold(a), fold(t), fold(info.get("artist")), fold(info.get("title"))):
            continue
        if meta["seconds"] > duration:
            # Only shorten an overrun when its measurements are almost
            # entirely frozen and both independent durations agree.
            if abs(float(info.get("duration") or 0) - duration) > fullsong.DUR_TOL:
                continue
            with np.load(learn.song_file(meta["key"]), allow_pickle=False) as z:
                env = z["env"]
            if len(env) < 2 or np.mean(np.diff(env) == 0) < .9:
                continue
        if fold(a) == fold(info.get("artist")):
            a = info["artist"]
        return a, t, path
    return None


def full_replacement(meta, source, update):
    """Rebuild only when the upload matches both player duration and preview."""
    from wled_audio.genre import GenreClassifier
    artist, title, path = source
    duration = float(meta["duration"])
    pe = fullsong.preview_env(np.load(path, allow_pickle=False))
    if len(pe) < 1500:
        raise ValueError("Short preview")
    with FETCH_LOCK:
        candidates = fullsong._candidates(artist, title, duration=duration)
        if not candidates and title.lower().endswith(" - edit"):
            # The same single is also published without the "Edit" suffix.
            track = title[:-7]
            entries = fullsong._search(f"ytsearch20:{artist} {track} Single Edit", playlistend=20)
            for entry in entries:
                seconds = float(entry.get("duration") or 0)
                if (abs(seconds - duration) <= fullsong.DUR_TOL + 1
                        and fullsong._title_ok(track, entry.get("title", ""))
                        and fullsong._artist_ok(artist, entry)
                        and re.fullmatch(r"[a-zA-Z0-9_-]{11}", entry.get("id") or "")):
                    candidates.append((entry["id"], "web", seconds))
    for candidate in candidates:
        update("Verifying full recording", video=candidate[0])
        try:
            with FETCH_LOCK:
                audio, info = fullsong.fetch_full(artist, title, duration, cands=[candidate])
        except RuntimeError:
            continue
        if audio is None or abs(len(audio) / SR - duration) > fullsong.DUR_TOL:
            continue
        analyzer, rec = fullsong._run_analyzer(audio, meta["key"], meta["title"], duration)
        r, at, out = fullsong.preview_match(fullsong._env(rec), pe=pe)
        if not fullsong.preview_ok(r, out):
            del analyzer, rec, audio
            continue
        classifier = GenreClassifier("effnet")
        checks = fullsong._genre_checks(audio, classifier if classifier.load("effnet") else None)
        result = learn.analyze(rec, analyzer.bass_idx, analyzer.treble_idx, checks)
        result["meta"].update(source="prelearn", yt=info["video_id"])
        match = dict(video=info["video_id"], matches=1, correlation=round(float(r), 4),
                     preview_at=round(float(at), 3), offset=0., original_seconds=meta["seconds"],
                     verification="Cached preview and track duration")
        return audio, result, match
    return None


def install_replacement(meta, staged, signatures, match):
    """Publish the complete, verified bundle with a separate backup for each original."""
    key = meta["key"]
    files = [Path(learn.song_file(key)), song_data.path_for(key), song_data.path_for(key, ".ready.json")]
    if not song_data._current(meta) or [signature(p) for p in files] != signatures:
        raise RuntimeError("Original changed while staging")
    if any(song_data.stem_path(meta, n).exists() for n in song_data.STEMS):
        raise RuntimeError("Original has retained stems")
    backup = REPORT / "maps" / f"{files[0].stem}-{time.time_ns()}"
    backup.mkdir(parents=True)
    for path in files:
        if path.is_file():
            shutil.copy2(path, backup / path.name)
    committed = []
    try:
        for i, path in enumerate(files):
            if signature(path) != signatures[i]:
                raise RuntimeError("Original changed before commit")
            os.replace(staged / path.name, path)
            committed.append(path)
        updated = song_data.read_map(key)["meta"]
        data = song_data._read(files[1])
        if (updated["key"] != key or
                (meta.get("duration") and abs(updated["seconds"] - meta["duration"]) > fullsong.DUR_TOL + .1)
                or song_data.needs_study(updated, False)
                or data.get("youtube_backfill") != match or data.get("learned_at") != updated["learned_at"]):
            raise RuntimeError("Full recording failed read-back")
    except Exception:
        for path in reversed(committed):
            prior = backup / path.name
            if prior.exists():
                shutil.copy2(prior, staged / path.name)
                os.replace(staged / path.name, path)
            else:
                os.replace(path, staged / path.name)
        raise


def repair(meta):
    key = meta["key"]
    path = Path(learn.song_file(key))
    status = REPORT / (path.stem + ".json")
    row = song_data._read(status)
    if not row:
        row = dict(id=path.stem, title=meta["title"], learned_at=meta["learned_at"],
                   seconds=meta["seconds"], stage="Unmatched")
    started = time.time()

    def update(stage, **fields):
        print(path.stem, stage, flush=True)

    try:
        if (REPORT / "pause").exists():
            return row
        signatures = [signature(p) for p in (path, song_data.path_for(key), song_data.path_for(key, ".ready.json"))]
        replacement = full_replacement(meta, repair_source(meta), update)
        if not replacement:
            row["reason"] = "No full upload matched both preview and duration. Original kept."
            return row
        audio, result, match = replacement
        # Each worker has its own process. Isolate all map and analysis writes
        # until both models have finished and the complete pair can be read.
        with tempfile.TemporaryDirectory(dir=REPORT) as temp:
            previous = learn.SONG_DIR
            try:
                learn.SONG_DIR = temp
                learn.save_song(result)
                data = song_data.study(audio, SR, result, progress=update)
                if (not data or data["errors"] or data.get("model_warnings")
                        or song_data.needs_study(result["meta"], False)):
                    raise RuntimeError("Incomplete replacement analysis")
                data["youtube_backfill"] = match
                song_data._write(song_data.path_for(key), data)
            finally:
                learn.SONG_DIR = previous
            install_replacement(meta, Path(temp), signatures, match)
        row = dict(id=path.stem, title=meta["title"], stage="Rebuilt", **match,
                   seconds=result["meta"]["seconds"], learned_at=result["meta"]["learned_at"],
                   chords=len(data["chords"]), instruments=len(data["instruments"]),
                   stems=data.get("stem_method"), started=started, updated=time.time(),
                   took=round(time.time()-started))
    except Exception as exc:
        row["reason"] = f"Full replacement failed. {exc}"[:220]
    finally:
        song_data._write(status, row)
    return row


def run(meta, recovery=False):
    key = meta["key"]
    stem = Path(learn.song_file(key)).stem
    status = REPORT / (stem + ".json")
    row = dict(id=stem, title=meta["title"], learned_at=meta.get("learned_at"),
               seconds=meta["seconds"], started=time.time())

    def update(stage, **fields):
        row.update(stage=stage, updated=time.time(), **fields)
        song_data._write(status, row)
        return row

    try:
        if (REPORT / "pause").exists():
            return update("Paused")
        original = [signature(song_data.path_for(key, s)) for s in (".analysis.json", ".ready.json")]
        if not song_data.needs_study(meta, False):
            return update("Current")
        if shutil.disk_usage(LIB).free < 2 * 1024**3:
            return update("Skipped", reason="Low disk space")
        update("Reading map")
        result = song_data.read_map(key)
        if result["meta"].get("learned_at") != meta.get("learned_at"):
            return update("Skipped", reason="Map changed")
        audio, info = fetch(meta, result["arrays"]["env"].astype(float), update, recovery)
        if audio is None:
            return update("Unmatched", reason=info)
        update("Analyzing", **info)
        data = song_data.study(audio, SR, result, keep_stems=False, progress=update, persist=False)
        if not data or not data.get("complete") or data["errors"] or data.get("model_warnings"):
            raise RuntimeError(str((data or {}).get("errors") or (data or {}).get("model_warnings") or "Map changed"))
        if data.get("instruments_method", "").split(" ")[0] != "MTG-Jamendo":
            raise RuntimeError("Missing instrument model")
        update("Saving")
        publish(meta, data, info, original)
        return update("Saved", chords=len(data["chords"]), instruments=len(data["instruments"]),
                      stems=data.get("stem_method"), took=round(time.time()-row["started"]))
    except Exception as exc:
        return update("Failed", reason=f"{type(exc).__name__}: {exc}"[:300])


def report(rows):
    counts = dict(Counter(r["stage"] for r in rows.values()))
    song_data._write(REPORT / "progress.json", dict(counts=counts, total=len(rows), updated=time.time(),
                                                   pid=os.getpid()))
    tmp = REPORT / "results.tmp"
    with tmp.open("w", newline="", encoding="utf-8-sig") as file:
        writer = csv.DictWriter(file, fieldnames="id title stage reason seconds video matches correlation offset chords instruments stems took".split(), extrasaction="ignore")
        writer.writeheader()
        for row in rows.values():
            writer.writerow({**row, "title": "'" + row["title"] if row["title"].startswith(("=", "+", "-", "@")) else row["title"]})
    try:
        tmp.replace(REPORT / "results.csv")
    except PermissionError:
        pass  # spreadsheet viewer has the previous progress snapshot open


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--apply", action="store_true", help="Download, verify and write completed analyses")
    parser.add_argument("--workers", type=int, choices=range(1, 7), default=2)
    parser.add_argument("--cuda", action="store_true", help="Run stem separation and Whisper on the GPU")
    parser.add_argument("--resume", action="store_true", help="Retain previous results, retry errors and process pending maps")
    parser.add_argument("--recover", action="store_true", help="Recheck unmatched entries, including partial captures from longer uploads")
    parser.add_argument("--repair", action="store_true", help="Back up and replace incomplete maps only when preview and duration match")
    parser.add_argument("--only", nargs="+", help="Restrict to the given map filenames without extensions")
    args = parser.parse_args()
    maps = [m for m in inventory() if not args.only or Path(learn.song_file(m["key"])).stem in args.only]
    maps.sort(key=lambda m: m["learned_at"], reverse=True)
    print(f"{len(maps)} maps, {sum(bool(m.get('yt')) for m in maps)} saved YouTube IDs", flush=True)
    if not args.apply:
        return
    if not all(song_models.available().values()) or not fullsong.available()[0]:
        raise RuntimeError("Install both music models and RAVE's YouTube downloader first")
    if args.cuda:
        import torch
        if not torch.cuda.is_available():
            raise RuntimeError("A CUDA-enabled PyTorch build is required for --cuda")
        print(f"Using {torch.cuda.get_device_name()} with {args.workers} workers", flush=True)
        os.environ["RAVE_ANALYSIS_DEVICE"] = "cuda"
    REPORT.mkdir(parents=True, exist_ok=True)
    import msvcrt
    with (REPORT / "running.lock").open("a+b") as lockfile:
        lockfile.seek(0)
        msvcrt.locking(lockfile.fileno(), msvcrt.LK_NBLCK, 1)
        if args.resume and (REPORT / "pause").exists():
            (REPORT / "pause").rename(REPORT / f"resumed-{time.time_ns()}")
        rows, queue = {}, []
        for meta in maps:
            stem = Path(learn.song_file(meta["key"])).stem
            current = not song_data.needs_study(meta, False)
            prior = song_data._read(REPORT / (stem + ".json"))
            if args.repair:
                rows[stem] = prior or dict(id=stem, title=meta["title"], seconds=meta["seconds"],
                                           stage="Current" if current else "Unmatched")
                if repair_source(meta):
                    queue.append(meta)
                continue
            if (args.resume or args.recover) and prior.get("learned_at") == meta.get("learned_at"):
                if (current and prior.get("stage") in ("Saved", "Rebuilt")) or (
                        not current and not args.recover and prior.get("stage") == "Unmatched"):
                    rows[stem] = prior
                    continue
            rows[stem] = dict(id=stem, title=meta["title"], seconds=meta["seconds"],
                              stage="Current" if current else "Queued")
            if not current:
                queue.append(meta)
        report(rows)
        ctx = mp.get_context("spawn")
        guard = ctx.Semaphore(min(2, args.workers))
        with ProcessPoolExecutor(args.workers, mp_context=ctx, initializer=initialize, initargs=(guard,)) as pool:
            jobs = []
            for meta in queue:
                if args.repair:
                    jobs.append(pool.submit(repair, meta))
                else:
                    stem = Path(learn.song_file(meta["key"])).stem
                    prior = song_data._read(REPORT / (stem + ".json"))
                    jobs.append(pool.submit(run, meta, args.recover and prior.get("stage") == "Unmatched"))
            for job in as_completed(jobs):
                row = job.result()
                rows[row["id"]] = row
                report(rows)
                print(row["id"], row["stage"], row.get("reason", row.get("took", "")), flush=True)
        print(Counter(r["stage"] for r in rows.values()), flush=True)


if __name__ == "__main__":
    main()
