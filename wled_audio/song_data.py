"""Offline analysis alongside a song map. Times in this file are relative to the captured audio.

The lighting engine never loads these large event lists. Write a new snapshot after
each stage so a long transcription doesn't hold up the rest of the library.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import tempfile
import threading
import time
from pathlib import Path

import numpy as np

from .learn import song_file

VERSION = 3
MELODY_VERSION = 2  # Refresh lead timing independently of the rest of the study.
_worker = threading.Lock()
_files = threading.RLock()
STEMS = ("vocals", "bass", "drums", "other")
STREAMS = {
    "sections": "Song map", "structure": "Arrangement", "chords": "Chords", "keys": "Key changes",
    "notes": "Polyphonic notes", "melody": "Play Along leads", "bassline": "Bassline", "instruments": "Instruments",
    "voices": "Vocal activity", "solos": "Solos", "drums": "Drum hits", "groove": "Groove",
    "emotion": "Mood", "stem_levels": "Stem levels", "vocals_text": "Transcription",
    "lyrics": "Lyrics", "meaning": "Meaning",
}


def path_for(key, suffix=".analysis.json"):
    return Path(song_file(key)).with_suffix(suffix)


def clear_library(directory):
    """Only RAVE's own song files, including audio. Report any locked files."""
    failed = 0
    with _files:
        try:
            for path in Path(directory).iterdir():
                if not re.fullmatch(r"[a-f0-9]{8}\.(npz|(?:ready|lyrics|analysis)\.json|(?:bass|drums|vocals|other)\.flac)",
                                    path.name):
                    continue
                try:
                    path.unlink(missing_ok=True)
                except OSError:
                    failed += 1
        except FileNotFoundError:
            pass
        except OSError:
            failed += 1
    return failed


def _read(path):
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
        return value if isinstance(value, dict) else {}
    except (OSError, ValueError):
        return {}


def _write(path, data):
    tmp = tempfile.NamedTemporaryFile("w", dir=path.parent, encoding="utf-8", delete=False)
    try:
        with tmp:
            json.dump(data, tmp, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
        os.replace(tmp.name, path)
    finally:
        Path(tmp.name).unlink(missing_ok=True)


def read_map(key):
    with np.load(song_file(key), allow_pickle=False) as z:
        meta = json.loads(str(z["meta"]))
        if meta["key"] != key:
            raise ValueError("Song identity mismatch")
        return dict(meta=meta, arrays={k: z[k] for k in z.files if k != "meta"})


def _current(meta):
    try:
        with np.load(song_file(meta["key"]), allow_pickle=False) as z:
            m = json.loads(str(z["meta"]))
        return m["key"] == meta["key"] and m.get("learned_at") == meta.get("learned_at")
    except (OSError, ValueError, KeyError):
        return False


def stem_path(meta, name):
    return path_for(meta["key"], f".{name}.flac")


def read_study(meta):
    key = meta["key"]
    data = _read(path_for(key))
    if data.get("key") != key or data.get("learned_at") != meta.get("learned_at"):
        data = {}
    if data and not data.get("complete") and data.get("updated", 0) < time.time() - 1800:
        data["stage"] = "Import again to finish" if meta.get("source") == "file" else "Replay to analyze"
    imported = _read(path_for(key, ".lyrics.json"))
    if imported.get("key") == key and isinstance(imported.get("text"), dict):
        data.update(imported["text"])
    return data


def needs_study(meta, keep_stems):
    """Only a small completion marker is read on a track change."""
    from .song_models import available
    state = _read(path_for(meta["key"], ".ready.json"))
    return (state.get("version") != VERSION or state.get("learned_at") != meta.get("learned_at")
            or any(present and not state.get("models", {}).get(k) for k, present in available().items())
            or not path_for(meta["key"]).is_file()
            or (keep_stems and not all(stem_path(meta, n).is_file() for n in STEMS)))


def needs_melody(meta):
    """A complete older study can gain the two leads on a Play Along replay."""
    from .song_stems import _weights
    ready = _read(path_for(meta["key"], ".ready.json"))
    return (ready.get("version") == VERSION and meta.get("learned_at") is not None
            and ready.get("learned_at") == meta["learned_at"]
            and (not ready.get("melody") or ready.get("melody_version", 1) != MELODY_VERSION)
            and _weights() is not None)


def _replay_offset(song, rec):
    """Locate the original capture in a replay. Reject seeks and remixes
    even when the player supplies the same title and duration.
    """
    from .hook_audio import verified_offset
    from .learn import HOP_RATE
    env = .5 * rec.flux[:rec.n].astype(float) + .5 * rec.fkick[:rec.n].astype(float)
    shift = verified_offset(song, env, replay=rec)
    return None if shift is None else shift * (rec.sr // HOP_RATE)


def add_replay_melody(song, rec):
    """Use a full live replay if no verified download was available."""
    if not rec.sr or not rec._audio_n:
        return
    skip = _replay_offset(song, rec)
    if skip is None or not needs_melody(song.meta):
        return
    size = round(song.meta["seconds"] * rec.sr)
    audio = rec.audio()[skip:skip + size]
    if len(audio) != size or not np.isfinite(audio).all():
        return
    add_melody(song, audio, rec.sr)


def _separate(audio, sr, on_leads):
    from . import song_stems
    if on_leads is None:
        return song_stems.separate(audio, sr)
    return song_stems.separate(audio, sr, on_leads=on_leads)


def add_melody(song, audio, sr, on_leads=None):
    """Add leads from aligned audio without replacing any other analysis."""
    from . import song_leads
    meta = song.meta
    path = path_for(meta["key"])
    marker = path_for(meta["key"], ".ready.json")
    with _worker:
        if not needs_melody(meta) or not _current(meta):
            return False
        stamp = path.stat().st_mtime_ns
        parts, method = _separate(audio[:round(meta["seconds"] * sr)], sr, on_leads)
        if method != "hdemucs_high":
            return False
        notes = song_leads.extract(parts, sr)
        with _files:
            if not _current(meta) or not needs_melody(meta) or path.stat().st_mtime_ns != stamp:
                return False
            data = _read(path)
            if (data.get("version") != VERSION or not data.get("complete") or data.get("key") != meta["key"]
                    or data.get("learned_at") != meta["learned_at"]):
                return False
            if not notes and data.get("melody"):
                return False
            data["melody"] = notes
            data.pop("melody_error", None)
            _write(path, data)
            _write(marker, dict(_read(marker), melody=True, melody_version=MELODY_VERSION))
    if on_leads:
        on_leads(data["melody"])
    return True


def import_song(path, keep_stems, progress, classifier=None):
    """Local files have their own content keys. Never replace a player's map by title alone."""
    from . import fullsong, learn
    progress("Reading audio")
    sr = fullsong.SR
    audio = fullsong._decode(str(path), learn.MAX_HOPS // learn.HOP_RATE)
    if len(audio) < 3 * sr or not np.isfinite(audio).all():
        raise ValueError("Choose a recording with at least three seconds of valid audio.")
    key = "file:" + hashlib.sha256(audio).hexdigest()
    progress("Finding beats and sections")
    analyzer, rec = fullsong._run_analyzer(audio, key, Path(path).stem, len(audio) / sr)
    checks = fullsong._genre_checks(audio, classifier)
    result = learn.analyze(rec, analyzer.bass_idx, analyzer.treble_idx, checks)
    result["meta"]["source"] = "file"
    del rec, analyzer
    if Path(song_file(key)).exists():
        previous = read_map(key)
        if previous["meta"].get("source") != "file":
            raise ValueError("This library key is already in use.")
    with _files:
        progress("Saving the song map")
        learn.save_song(result)
    study(audio, sr, result, keep_stems, progress)
    return key


def export_song(key, destination):
    result = read_map(key)
    data = read_study(result["meta"])
    result["analysis"] = data
    result["timebase"] = dict(unit="seconds", origin="capture start", song_offset=result["meta"]["pos0"],
                              frames_per_second=100, flags=dict(onset=1, kick=2, snare=4, hihat=8))
    result["arrays"] = {k: v.tolist() for k, v in result["arrays"].items()}
    _write(Path(destination), result)


def attach_lyrics(meta, text):
    from .song_lyrics import from_text
    result = from_text(text, meta["seconds"], meta.get("pos0", 0.))
    if not result.get("lyrics"):
        raise ValueError("No readable lyrics found")
    with _files:
        if not _current(meta):
            raise ValueError("The song changed. Refresh the library first.")
        _write(path_for(meta["key"], ".lyrics.json"), dict(key=meta["key"], text=result))


def _levels(parts, sr, step=None):
    rows = []
    length = len(parts["vocals"])
    step = step or sr
    for i in range(0, length, step):
        levels = {name: round(10 * np.log10(max(1e-12, float(np.mean(x[i:i+step] ** 2)))), 2)
                  for name, x in parts.items()}
        loudest = max(levels, key=levels.get)
        rows.append(dict(start=i / sr, end=min(length, i+step) / sr,
                         label=loudest.title() if levels[loudest] > -70 else "Quiet", dbfs=levels))
    return rows


def _save_stems(meta, parts, sr):
    import soundfile as sf
    gain = 1 / max(1., *(float(np.max(np.abs(x))) for x in parts.values()))
    with tempfile.TemporaryDirectory(dir=path_for(meta["key"]).parent) as tmp:
        for name in STEMS:
            sf.write(Path(tmp, name + ".flac"), parts[name] * gain, sr, subtype="PCM_24")
        with _files:
            if _current(meta):
                for name in STEMS:
                    os.replace(Path(tmp, name + ".flac"), stem_path(meta, name))
    return gain


def _audible(row, name, margin):
    levels = row["dbfs"]
    return levels[name] > max(-60, max(levels.values()) - margin)


def _stem_voices(parts, sr):
    """Require consecutive foreground evidence, then follow softer syllables."""
    from .song_instruments import _section
    rows = _levels(parts, sr, sr // 4)
    strong = np.array([_audible(r, "vocals", 14) for r in rows])
    support = np.array([_audible(r, "vocals", 21) for r in rows])
    vocal = strong & (np.r_[False, strong[:-1]] | np.r_[strong[1:], False])
    for _ in range(2):
        vocal |= support & (np.r_[False, vocal[:-1]] | np.r_[vocal[1:], False])
    voices = []
    for row, active, uncertain in zip(rows, vocal, support):
        if row["label"] == "Quiet":
            label, confidence = "Silence", 1.
        elif active:
            label, confidence = "Vocal", .85 if _audible(row, "vocals", 14) else .55
        elif uncertain:
            label, confidence = "Unknown", 0.
        else:
            label, confidence = "Instrumental", .8
        _section(voices, row["start"], row["end"], label, confidence)
    return voices


def _voice_evidence(data):
    """Whisper often invents words on near-silent vocal leakage from an instrumental."""
    voices = data.get("voices", [])
    if data.get("stem_method") == "hdemucs_high":
        if data.get("voices_method"):
            return sum(v["end"] - v["start"] for v in voices if v["label"] == "Vocal") >= 1.
        return any(_audible(r, "vocals", 14) for r in data["stem_levels"])
    return not voices or any(v["label"] in ("Vocal", "Unknown") for v in voices)


def _refine(data, parts, audio, sr, meta, arrays):
    from . import song_harmony, song_rhythm

    def retain(field, events, method):
        data["mix_" + field] = data.get(field, [])
        data[field] = events
        data[field + "_method"] = method

    voices = _stem_voices(parts, sr)
    retain("voices", voices, "HDemucs vocal level relative to backing")
    if data.get("solos"):
        retain("solos", [s for s in data["solos"] if not any(
            v["label"] == "Vocal" and min(v["end"], s["end"]) - max(v["start"], s["start"]) >= .5
            for v in voices)], "Instrument tags checked against HDemucs vocals")
    levels = data["stem_levels"]
    drums = [bool(_audible(r, "drums", 23)) for r in levels]
    bass = [bool(_audible(r, "bass", 25)) for r in levels]
    # Kick overtones can obscure an otherwise stable chord. Resolve pitched
    # and percussive events separately and export the original observations too.
    if any(drums):
        pitched = song_harmony.analyze(audio - parts["drums"], sr, meta, arrays)
        for field in ("chords", "keys", "notes"):
            if pitched[field]:
                retain(field, pitched[field], "HDemucs mix without drums")
    percussion = (song_rhythm.percussion(parts["drums"], sr, meta, arrays, drums)
                  if any(drums) else dict(drums=[], groove=[]))
    for field, events in percussion.items():
        retain(field, events, "HDemucs drums")
    isolated = song_harmony.analyze(parts["bass"], sr, meta, arrays)["bassline"] if any(bass) else []
    retain("bassline", [e for e in isolated if bass[int(e["start"])]], "HDemucs bass")
    if data.get("instrument_method") == "YAMNet":
        from . import song_instruments
        tagged = song_instruments.accompaniment(data["instruments"], parts["other"], sr)
        retain("instruments", tagged, "YAMNet mix and HDemucs accompaniment")


def study(audio, sr, result, keep_stems=False, progress=None, *, persist=True, on_leads=None):
    """Analyze a saved map. Batch callers can validate the result before publishing."""
    if keep_stems and not persist:
        raise ValueError("A staged study cannot save audio")
    from . import song_harmony, song_instruments, song_lyrics, song_models, song_rhythm
    meta, arrays = result["meta"], result["arrays"]
    data = dict(version=VERSION, key=meta["key"], learned_at=meta.get("learned_at"),
                sample_rate=sr, errors={}, complete=False, saved_stems=False)

    def publish(stage):
        data["stage"] = stage
        data["updated"] = time.time()
        with _files:
            if not _current(meta):
                return False
            if persist:
                _write(path_for(meta["key"]), data)
        if progress:
            progress(stage)
        return True

    def run(stage, function, samples, **kwargs):
        if not publish(stage):
            return False
        try:
            output = function(samples, sr, meta, arrays, **kwargs)
            json.dumps(output, allow_nan=False)
            data.update(output)
        except Exception as exc:
            data["errors"][stage] = str(exc)[:240] or type(exc).__name__
        return True

    def separate():
        try:
            parts, method = _separate(audio, sr, on_leads)
            data.update(stem_method=method, stem_levels=_levels(parts, sr))
            if method == "hdemucs_high":
                # Save only note events. Play Along can still use the mix if
                # tracing the two leads fails or this is an older study.
                try:
                    from . import song_leads
                    melody = song_leads.extract(parts, sr)
                    json.dumps(melody, allow_nan=False)
                    data["melody"] = melody
                    if on_leads:
                        on_leads(melody)
                except Exception as exc:
                    data["melody_error"] = str(exc)[:240] or type(exc).__name__
            return parts
        except Exception as exc:
            data["errors"]["Stems"] = str(exc)[:240]

    with _worker:
        audio = audio[:round(sr * meta["seconds"])]
        # A first play gets the pitch track as soon as possible. Reuse
        # exactly the same separation for all remaining study stages.
        if on_leads:
            if not publish("Separating stems"):
                return
            parts = separate()
        if not run("Rhythm and arrangement", song_rhythm.analyze, audio):
            return
        if not run("Harmony and notes", song_harmony.analyze, audio):
            return
        if not run("Instruments and voice", song_instruments.analyze, audio):
            return
        if not on_leads:
            if not publish("Separating stems"):
                return
            parts = separate()
        voice = audio
        if parts and data["stem_method"] == "hdemucs_high":
            voice = parts["vocals"]
            try:
                _refine(data, parts, audio, sr, meta, arrays)
            except Exception as exc:
                data["errors"]["Stem analysis"] = str(exc)[:240]
        if parts and keep_stems:
            try:
                data["stem_gain"] = _save_stems(meta, parts, sr)
                data["saved_stems"] = True
            except Exception as exc:
                data["errors"]["Stems"] = str(exc)[:240]
        del parts
        models = song_models.available()
        if any(models.values()):
            if not publish("Checking chords and instruments"):
                return
            song_models.refine(data, audio, sr)
        if _voice_evidence(data):
            voices = data["voices"] if data.get("voices_method") else None
            if not run("Transcribing vocals", song_lyrics.analyze, voice, voices=voices):
                return
            if data.get("lyrics_status", "").startswith("Local Whisper failed"):
                data["errors"]["Transcription"] = data["lyrics_status"]
        else:
            data.update(vocals_text=[], lyrics=[], meaning=[],
                        lyrics_status="No clear vocal detected. Import LRC or TXT lyrics if available.")
        data["complete"] = True
        if publish("Ready" if not data["errors"] else "Partial results") and persist and not data["errors"]:
            with _files:
                if _current(meta):
                    _write(path_for(meta["key"], ".ready.json"),
                           dict(version=VERSION, learned_at=meta.get("learned_at"), models=models,
                                melody="melody" in data, melody_version=MELODY_VERSION))
    return data
