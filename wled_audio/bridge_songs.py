"""Song data browser. Send only the overview and visible slice of events to Qt Quick."""
from __future__ import annotations

import bisect
import re
import threading
from pathlib import Path

import numpy as np
from PySide6.QtCore import QObject, Property, QUrl, Signal, Slot
from PySide6.QtGui import QDesktopServices
from PySide6.QtWidgets import QFileDialog

from . import song_data as data
from .bridge_game import learned_songs


def overview(key):
    song = data.read_map(key)
    m, arr = song["meta"], song["arrays"]
    info = data.read_study(m)
    events = {k: info.get(k, []) for k in data.STREAMS}
    events["sections"] = [dict(start=a, end=b, label=r.title()) for a, b, r in m["sections"]]
    streams = [dict(key=k, text=title, count=len(events[k])) for k, title in data.STREAMS.items()]
    for rows in events.values():
        rows.sort(key=lambda r: r["start"])
    # Keep a bounded overview even for very long songs.
    curve = arr["inten"]
    intensity = [float(seg.mean() / 255.) for seg in np.array_split(curve, min(400, len(curve)))]
    counts = []
    for field, caption in (("chords", "chords"), ("notes", "notes"), ("drums", "drum hits")):
        if events[field]:
            counts.append(f"{len(events[field]):,} {caption}")
    if events["keys"]:
        counts.insert(0, events["keys"][0]["label"])
    if events["melody"]:
        counts.append("Play Along hooks ready")
    methods = {"spectral": "Spectral estimates", "hdemucs_high": "HDemucs"}
    report = dict(key=key, title=m["title"], seconds=m["seconds"], bpm=float(m.get("bpm", 0)),
                  canPrepareHooks=(m.get("source") != "file" and bool(m.get("yt") or " – " in m["title"])
                                   and data.needs_melody(m)),
                  meter=m.get("beats_per_bar", 4), genre=(m.get("genre") or "").upper(),
                  stage=info.get("stage", "Replay to analyze"), summary="  ·  ".join(counts),
                  lyricsStatus=info.get("lyrics_status", ""), stemMethod=methods.get(info.get("stem_method"), ""),
                  instrumentMethod=info.get("instruments_method", info.get("instrument_method", "")),
                  voiceMethod=info.get("voices_method", info.get("instrument_method", "")),
                  soloMethod=info.get("solos_method", info.get("instrument_method", "")),
                  chordMethod=info.get("chords_method", "Spectral estimates"),
                  savedStems=all(data.stem_path(m, name).is_file() for name in data.STEMS),
                  errors="\n".join(f"{k} — {v}" for k, v in
                                   {**info.get("errors", {}), **info.get("model_warnings", {})}.items()),
                  sections=events["structure"] or events["sections"], intensity=intensity, streams=streams)
    return report, events


def row(e):
    def format_value(value):
        if isinstance(value, float):
            return f"{value:.4g}"
        if isinstance(value, dict):
            return "  ·  ".join(f"{key} {format_value(v)}" for key, v in value.items())
        if isinstance(value, list):
            return ", ".join(format_value(x) for x in value)
        if value is None:
            return "—"
        return str(value)
    if "similarities" in e:
        e = dict(e)
        e.pop("similarities")
    if "scores" in e:
        e = dict(e)
        top = sorted(e.pop("scores").items(), key=lambda x: -x[1])[:5]
        e.pop("activity", None)
        e.pop("instruments", None)
        if top:
            e["top_scores"] = dict(top)
    extra = [f"{k.replace('_', ' ').capitalize()}  {format_value(v)}" for k, v in e.items()
             if k not in ("start", "end", "label", "confidence")]
    return dict(start=e["start"], end=e["end"], label=e["label"], confidence=e.get("confidence", -1.),
                detail="   ·   ".join(extra))


class SongLibrary(QObject):
    changed = Signal()
    stateChanged = Signal()
    _progress = Signal(str)
    _finished = Signal(object)

    def __init__(self, backend):
        super().__init__(backend)
        self.backend = backend
        self._songs, self._report, self._events = [], {}, {}
        self._busy, self._status = False, ""
        self._generation = 0
        self._stamp = None
        self._progress.connect(self._message)
        self._finished.connect(self._done)

    songs = Property("QVariantList", lambda self: self._songs, notify=changed)
    report = Property("QVariantMap", lambda self: self._report, notify=changed)
    status = Property(str, lambda self: self._status, notify=stateChanged)
    busy = Property(bool, lambda self: self._busy, notify=stateChanged)

    def clear(self):
        self._generation += 1
        self._songs, self._report, self._events = [], {}, {}
        self._busy = False
        self._message("")
        self.changed.emit()

    @Slot(str)
    def _message(self, text):
        self._status = text
        self.stateChanged.emit()

    @Slot(object)
    def _done(self, result):
        generation, items, report, events, stamp, error = result
        if generation != self._generation:
            return
        self._busy = False
        if not error:
            self._songs, self._report, self._events, self._stamp = items, report, events, stamp
            self.changed.emit()
        self._message(error)

    @staticmethod
    def _snapshot(key):
        directory = data.path_for(key).parent
        return tuple(path.stat().st_mtime_ns if path.exists() else 0
                     for path in (directory, data.path_for(key), data.path_for(key, ".npz")))

    def poll(self):
        if not self._busy:
            try:
                stamp = self._snapshot(self._report.get("key", ""))
                if self._stamp != stamp:
                    self._load(rescan=self._stamp is None or self._stamp[0] != stamp[0])
            except OSError:
                pass

    def _load(self, requested="", action=None, rescan=True):
        if self._busy:
            return
        self._busy = True
        self._message("Reading song data…")
        generation = self._generation
        preferred = requested or self._report.get("key") or self.backend.engine.learner.key
        cached = self._songs

        def work():
            try:
                chosen = (action() if action else "") or preferred
                items = learned_songs() if rescan else cached
                if items and not any(s["key"] == chosen for s in items):
                    chosen = items[0]["key"]
                stamp = self._snapshot(chosen if items else "")
                report, events = overview(chosen) if items else ({}, {})
                result = generation, items, report, events, stamp, ""
            except Exception as exc:
                result = generation, [], {}, {}, None, str(exc) or type(exc).__name__
            try:
                self._finished.emit(result)
            except RuntimeError:
                pass  # The window closed while reading the file.
        threading.Thread(target=work, daemon=True).start()

    @Slot()
    def refresh(self):
        self._load()

    @Slot(str)
    def selectSong(self, key):
        if key and key != self._report.get("key"):
            self._load(key, rescan=False)

    @Slot(str, int, int, result="QVariantList")
    def events(self, stream, offset, limit):
        start = max(0, offset)
        return [row(e) for e in self._events.get(stream, [])[start:start + max(0, min(limit, 200))]]

    @Slot(str, float, result=int)
    def locate(self, stream, t):
        rows = self._events.get(stream, [])
        i = bisect.bisect_right(rows, t, key=lambda e: e["start"]) - 1
        if i >= 0 and rows[i]["end"] <= t and i+1 < len(rows):
            i += 1
        # A chord, drum combination or polyphonic moment can start together.
        return bisect.bisect_left(rows, rows[i]["start"], key=lambda e: e["start"]) if i >= 0 else 0

    @Slot(float, result="QVariantList")
    def atTime(self, seconds):
        """A simultaneous readout, including rests between events."""
        values = []
        for field, title in (("chords", "Chord"), ("bassline", "Bass"), ("instruments", "Instrument"),
                             ("voices", "Voice"), ("groove", "Groove"), ("emotion", "Mood")):
            events = self._events.get(field)
            if not events:
                continue
            i = bisect.bisect_right(events, seconds, key=lambda e: e["start"]) - 1
            label = events[i]["label"] if i >= 0 and seconds < events[i]["end"] else "—"
            values.append(dict(key=field, title=title, label=label))
        return values

    @Slot()
    def importAudio(self):
        file, _ = QFileDialog.getOpenFileName(None, "Analyze local song", "",
                                              "Audio (*.mp3 *.m4a *.aac *.flac *.ogg *.opus *.wav *.wma *.aiff)")
        if file:
            keep = self.backend.settings.get("keep_stems", False)
            classifier = self.backend.engine.genre.classifier if self.backend.settings.get("use_ai") else None
            generation = self._generation

            def progress(stage):
                if self._generation != generation:
                    raise InterruptedError("The library was cleared")
                self._progress.emit(stage)

            self._load(action=lambda: data.import_song(file, keep, progress, classifier))

    @Slot()
    def prepareHooks(self):
        """Learn the selected song before playback without interrupting the show."""
        if not (self._report.get("canPrepareHooks") and self.backend.settings.get("prelearn_full")
                and self.backend.settings.get("learn_songs", True)):
            return
        key = self._report["key"]

        def prepare():
            from .fullsong import FullSongWorker
            from .nowplaying import song_identity
            meta = data.read_map(key)["meta"]
            if meta.get("source") == "file" or not data.needs_melody(meta):
                return
            artist, sep, title = meta["title"].partition(" – ")
            artist, title, _ = song_identity(artist, title) if sep else ("", artist, False)
            result = []
            # _load already runs off the UI thread. Keep the download and
            # stem inference in the same child process used during playback.
            worker = FullSongWorker(
                key, artist, title, meta["title"], meta.get("duration"), None, None,
                lambda k, ok, msg: result.append((ok, msg)),
                lambda k, status: self._progress.emit(status.capitalize() + "…"),
                hooks_at=meta["learned_at"], leads_cb=self.backend.engine._on_leads, background=True)
            worker.run()
            ok, message = result[0]
            if not ok and data.needs_melody(meta):
                raise RuntimeError(message or "Couldn't verify a recording for this song.")

        self._load(key, prepare, rescan=False)

    @Slot()
    def importLyrics(self):
        if not self._report:
            return
        key = self._report["key"]
        file, _ = QFileDialog.getOpenFileName(None, "Import lyrics", "", "Lyrics (*.lrc *.txt)")
        if file:
            def attach():
                if Path(file).stat().st_size > 1024 * 1024:
                    raise ValueError("Choose a lyric file smaller than 1 MB.")
                text = Path(file).read_text(encoding="utf-8-sig")
                data.attach_lyrics(data.read_map(key)["meta"], text)
            self._load(key, attach, rescan=False)

    @Slot()
    def exportData(self):
        if not self._report:
            return
        key = self._report["key"]
        name = re.sub(r'[<>:"/\\|?*\x00-\x1f]', "_", self._report["title"])[:110]
        path, _ = QFileDialog.getSaveFileName(None, "Export raw song data", name + ".json", "JSON (*.json)")
        if path:
            def export():
                self._progress.emit("Exporting raw data…")
                data.export_song(key, path)
            self._load(key, export, rescan=False)

    @Slot()
    def openStems(self):
        if self._report.get("savedStems"):
            import subprocess
            path = data.stem_path(self._report, "vocals")
            try:
                subprocess.Popen(["explorer.exe", "/select,", str(path)])
            except OSError:
                QDesktopServices.openUrl(QUrl.fromLocalFile(str(path.parent)))
