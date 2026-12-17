"""The Pad game page's side of the bridge: start the game, choose how it is played, set
its timing and sounds, practise a part of a song, and list every learned song with its
best scores. The game itself is drawn by the visualizer, over the light wall
(game_view.py). The page (GamePage.qml) shows the `g_...` values and calls the slots."""
from __future__ import annotations

import glob
import json
import os
import threading

import numpy as np
from PySide6.QtCore import QObject, Signal, Slot
from PySide6.QtWidgets import QFileDialog

from . import surge
from .game import DIFF_KEYS, MODES
from .game_sound import MELODIC
from .learn import song_file

HOW = {
    "along": "Follow the melody on pads 1 – 4 of bank A or D F J K in the visualizer. "
             "Hold notes with tails. Add your own fills or leave the gaps quiet.",
    "pads": "Pads 1 – 4 of bank A are the four lanes; pads 5 – 8 are the same lanes again, for your other hand. "
            "A lane is how the note sounds: low on the left, high on the right. Any bank B pad fires show time.",
    "kit": "A small drum kit on bank A: pad 1 is the kick, 2 the snare, 3 the hi-hat and 4 the crash (pads 5 – 8 the "
           "same again). Any bank B pad fires show time.",
    "keys": "Five lanes on the keys: C, D, E, F and G, in any octave. Any pad fires show time.",
    "duel": "Two players, the same notes: bank A against bank B (press the Bank button for the second player's pads, "
            "or use a second controller set to bank B's notes). Each has half the strip. Show time fires by itself "
            "when a meter is full.",
}
RULES = ("Hit a lane's pad when its note reaches the line; keep it down for a note with a tail. A bar between notes "
         "means: together. Good playing fills the meter beside the lanes: from half full it can be fired as show "
         "time, which doubles the points and turns the lights up for as long as it lasts. On a drop, every pad at once "
         "sets off the blinders. Without a controller: D F J K and the space bar, in the visualizer window.")
ALONG_RULES = ("Play each note as it reaches the line. The four notes follow the riff, lowest on the left. "
               "Pads 5 – 8 mirror pads 1 – 4. Extra notes never break your run, even on Hard. "
               "The music stays at your chosen volume if you miss. "
               "Once the meter is half full, press Space or a bank B pad for double points and brighter lights.")
TEACH_RULES = ("Each repeating riff starts with Listen. RAVE plays it for you without scoring. "
               "Together adds a quiet guide while you play. Your lead dims the notes and silences the guide. "
               "Freestyle scores only the last note. Play whatever you like before it. "
               "Changing this setting mid-round turns the round into practice with no best score.")
PART_TEXT = {
    "auto": "The tune, on the instrument that fits the song: guitar for rock and metal, keys for classical and "
            "pop. Electronic and hip-hop are their drums, and the tune where one stands out. The keys always "
            "play the tune.",
    "tune": "The notes follow the tune all the way: the guitar, the keys, the voice. Drums only fill the gaps.",
    "drums": "The notes follow the kick, snare and hi-hat."}
LOOP_HELP = ("Loops the part of the song that is playing, so you can learn it. It needs a player that lets RAVE "
             "jump back in the song (Spotify does).")
LOOP_NEEDS = "Start the game and a learned song first; then this loops the part that is playing."


def learned_songs() -> list[dict]:
    """Every learned song: key, title, seconds (read from the song files' headers)."""
    out = []
    for path in glob.glob(os.path.join(os.path.dirname(song_file("x")), "*.npz")):
        try:
            with np.load(path, allow_pickle=False) as z:
                m = json.loads(str(z["meta"]))
            out.append(dict(key=m.get("key", ""), title=m.get("title", "").replace(" - Topic", ""),
                            seconds=float(m.get("seconds", 0.0))))
        except Exception:
            pass
    return sorted(out, key=lambda s: s["title"].lower())


class GameCtl(QObject):
    songsReady = Signal(list)

    def __init__(self, backend, parent=None):
        super().__init__(parent)
        self.backend = backend
        self.engine = backend.engine
        self.settings = backend.settings
        self.game = self.engine.game
        self._songs: list[dict] = []
        self._table_key = None
        self._loading = False
        self._patch_i = 0
        self._loop_note = ""
        self._surge_missing = surge.missing()
        self.songsReady.connect(self._got_songs)
        backend.K["gameHow"] = HOW
        backend.K["gameRules"] = RULES
        backend.K["alongRules"] = ALONG_RULES
        backend.K["teachRules"] = TEACH_RULES
        backend.K["alongSounds"] = [s for s in backend.K["sounds"] if s["key"] in ("off", "auto", *MELODIC)]
        backend.K["alongPatches"] = [surge.NAMES[n] for n in surge.SOUNDS if n in MELODIC]
        self._show_patch()

    # ------------------------------------------------------------------ sound
    def sound_changed(self, key: str):
        self.backend.save()
        g = self.game
        if g.on and key != "off" and (g.chart is not None or g.mode == "along"):
            g._get_sound()
            g._prepare_sound(g.chart)

    def surge_changed(self, on: bool):
        self.backend.save()
        self._surge_missing = surge.missing()
        self.game.sync_surge()
        self._show_patch()

    def _patch_sound(self) -> str:
        return surge.SOUNDS[max(0, min(len(surge.SOUNDS) - 1, self._patch_i))]

    def _show_patch(self, note: str = ""):
        name = self._patch_sound()
        chosen = self.settings.get("game_surge_patches") or {}
        path = surge.patch_for(name, chosen)
        own = bool(chosen.get(name)) and path == chosen.get(name)
        L = self.backend.live
        L("g_patch_index", self._patch_i)
        L("g_patch_name", note or ((os.path.splitext(os.path.basename(path))[0] + ("" if own else " (default)"))
                                   if path else "No patch found"))
        usable = bool(self.settings.get("game_surge", True)) and not self._surge_missing
        L("g_patch_usable", usable)
        L("g_patch_own", usable and own)

    @Slot(int)
    def setPatchSound(self, i: int):
        self._patch_i = int(i)
        self._show_patch()

    @Slot()
    def pickPatch(self):
        name = self._patch_sound()
        cur = surge.patch_for(name, self.settings.get("game_surge_patches"))
        start = os.path.dirname(cur) if cur else next(iter(surge.data_dirs()), "")
        path, _ = QFileDialog.getOpenFileName(None, f"Surge XT patch for {surge.NAMES[name].lower()}", start,
                                              "Surge XT patches (*.fxp)")
        if not path:
            return
        try:
            surge.state_for(path)                          # a Surge patch at all?
        except Exception:
            self._show_patch("That file is not a Surge XT patch")
            return
        self._put_patch(os.path.normpath(path))

    @Slot()
    def resetPatch(self):
        self._put_patch(None)

    def _put_patch(self, path):
        self.game.set_surge_patch(self._patch_sound(), path)
        self.backend.save()
        self._show_patch()

    # ------------------------------------------------------------------ actions
    @Slot()
    def toggle(self):
        g = self.game
        if g.on:
            g.stop()
        else:
            g.start(g.diff, g.mode)
            self.backend.goto.emit("visualizer")
        self.refresh(True)

    @Slot(str)
    def setMode(self, k: str):
        self.game.set_mode(k)
        if k == "along" and self._patch_sound() in surge.DRUMS:
            self.setPatchSound(0)
        self.backend.put("game_mode", k)
        self._table_key = None
        self.backend.save()
        self.refresh(True)

    @Slot(str)
    def setDiff(self, k: str):
        if k not in DIFF_KEYS:
            return
        self.game.set_diff(k)
        self.backend.put("game_diff", k)
        self.backend.save()
        self.backend.live("g_diff", k)

    @Slot(str)
    def setPart(self, k: str):
        self.game.set_part(k)
        self.backend.live("g_part", k)

    @Slot()
    def calibrate(self):
        g = self.game
        if g.calib is not None:
            g.calibrate(False)
            return
        if not g.on:
            g.start(g.diff, g.mode)
        g.calibrate(True)
        self.backend.goto.emit("visualizer")

    @Slot()
    def practice(self):
        g = self.game
        self._loop_note = ""
        if g.loop is not None:
            g.practice(False)
        elif not g.practice(True):
            self._loop_note = LOOP_NEEDS
        self.refresh(True)

    # ------------------------------------------------------------------ what it shows
    def load_songs(self):
        if self._loading:
            return
        self._loading = True
        threading.Thread(target=lambda: self.songsReady.emit(learned_songs()), daemon=True).start()

    def _got_songs(self, songs: list):
        self._loading = False
        if songs != self._songs:
            self._songs = songs
            self.refresh(True)

    def refresh(self, slow: bool = False):
        g = self.game
        L = self.backend.live
        L("g_on", bool(g.on))
        if not slow:
            return
        chart = g.chart
        title = chart.title if chart is not None else ""
        guided = chart is not None and len(chart.t) > 0
        if g.mode == "along":
            st = {"idle": "Start to play freely. Put on a song RAVE knows to follow its melody and riffs.",
                  "waiting": "Free play · Start a learned song to follow its melody.",
                  "unknown": "Free play · RAVE hasn't learned this song yet.",
                  "paused": f"Paused · {title} · You can still play the pads.",
                  "playing": f"Playing {title} · {g.playing()}" if guided else
                             "Free play · No melody to follow. Play without a score.",
                  }.get(g.status, "")
            if self.settings.get("game_sound") == "off" or self.settings.get("game_sound_vol") == 0:
                st += " The pads are silent. Check Sound below."
        else:
            st = {"idle": "The game is off. Start it, then play a song RAVE has learned: its tune and its drums become the "
                          "notes, over the light wall on the Visualizer page.",
                  "waiting": "Waiting for a song RAVE knows.",
                  "unknown": "RAVE hears this song for the first time. Let it play through once; next time it is a game.",
                  "paused": f"Paused: {title}",
                  "playing": f"Playing {title}" if title and guided else "That was the song. The next one starts a new round.",
                  }.get(g.status, "")
        if g.on and g.calib is not None:
            st = "Timing check: tap any pad on the beat of the song."
        L("g_status", st)
        L("g_mode", g.mode)
        L("g_diff", g.diff)
        L("g_part", g.part)
        pt = "The drum kit is always the drums." if g.mode == "kit" else PART_TEXT.get(g.part, "")
        if g.on and guided and g.mode != "along":
            sg = g._song
            pt = f"Now: {g.playing().lower()}. " + ("" if chart.led < 0.2 or getattr(sg, "tone", None) is not None else
                                                     "This song has no stored notes yet (they come when it has played "
                                                     "once more), so the tune is a rough guess. ") + pt
        L("g_part_text", pt)
        L("g_calib", g.calib is not None)
        snd = g.sound
        sb = snd.surge if snd is not None else None
        L("g_surge_note", (self._surge_missing if self._surge_missing else
                           "" if not self.settings.get("game_surge", True) else
                           sb.error if sb is not None and sb.error else
                           "Loading Surge XT…" if sb is not None and not sb.ready else
                           "Surge XT plays the notes." if sb is not None else
                           "Surge XT plays the notes once the game starts."))
        vol = g.volume
        L("g_duck_note", ("Not with two players." if g.mode == "duel" else
                          "Needs the pycaw package (pip install pycaw)." if vol is not None and not vol.ok else
                          f"Turning down: {vol.found}" if vol is not None and vol.found else ""))
        if g.loop is not None:
            a, b = g.loop
            self._loop_note = ""
            lt = (f"Looping {int(a) // 60}:{int(a) % 60:02d} – {int(b) // 60}:{int(b) % 60:02d}. At the end of the part "
                  "RAVE asks the player to jump back. No best score while practising.")
        else:
            lt = self._loop_note or LOOP_HELP
        L("g_loop_text", lt)
        L("g_looping", g.loop is not None)
        key = (len(self._songs), g.score_mode, json.dumps(g.scores.data, sort_keys=True))
        if key != self._table_key:
            self._table_key = key
            self._fill()

    def _fill(self):
        g = self.game
        score_mode = g.score_mode
        songs = self._songs
        L = self.backend.live
        L("g_songs_note", f"{len(songs)} songs  ·  best scores for {MODES[g.mode]['name']}"
                          + ("  ·  Teach riffs on" if score_mode == "along_teach" else "")
                          + ("  ·  two players keep no best scores" if g.mode == "duel" else ""))
        rows = []
        for s in songs:
            sec = int(s["seconds"])
            cells = [s["title"], f"{sec // 60}:{sec % 60:02d}"]
            for d in DIFF_KEYS:
                e = g.scores.entry(s["key"], score_mode, d)
                cells.append(f"{e.get('grade', '')}   {int(e.get('score', 0)):,}".replace(",", " ") if e else "–")
            rows.append(cells)
        L("g_songs", rows)
