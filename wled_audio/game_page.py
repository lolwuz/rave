"""The Game page: start the pad game, choose how it is played, set its timing, practise a part
of a song, and see every learned song with its best scores. The game itself is drawn by the
visualizer, over the light wall (game_view.py)."""
from __future__ import annotations

import glob
import json
import os
import threading

import numpy as np
from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import QFileDialog, QHBoxLayout, QHeaderView, QTableWidgetItem, QVBoxLayout, QWidget
from qfluentwidgets import (BodyLabel, CaptionLabel, ComboBox, PrimaryPushButton, PushButton, SegmentedWidget, Slider,
                            SwitchButton, TableWidget)

from .game import DIFF_KEYS, DIFFS, MODE_KEYS, MODES, PARTS
from .game_sound import INSTRUMENTS
from .learn import song_file
from . import surge

HOW = {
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


class GamePanel(QWidget):
    songs_ready = Signal(list)

    def __init__(self, engine, settings: dict, card, save, show_game, parent=None):
        """card: the app's glass Card class; show_game(): bring the visualizer to the front."""
        super().__init__(parent)
        self.engine, self.settings, self.save, self.show_game = engine, settings, save, show_game
        self.game = engine.game
        self._songs: list[dict] = []
        self._table_key = None
        self._loading = False
        v = QVBoxLayout(self)
        v.setContentsMargins(0, 0, 0, 0)
        v.setSpacing(14)

        # play
        c = card("Play", self)
        row = QHBoxLayout()
        row.setSpacing(10)
        self.status = BodyLabel("", c)
        self.status.setWordWrap(True)
        row.addWidget(self.status, 1)
        self.mode_seg = SegmentedWidget(c)
        for k in MODE_KEYS:
            self.mode_seg.addItem(k, MODES[k]["name"], onClick=lambda *_, k=k: self._set_mode(k))
        self.mode_seg.setCurrentItem(self.game.mode)
        row.addWidget(self.mode_seg)
        self.diff_seg = SegmentedWidget(c)
        for k in DIFF_KEYS:
            self.diff_seg.addItem(k, DIFFS[k]["name"], onClick=lambda *_, k=k: self._set_diff(k))
        self.diff_seg.setCurrentItem(self.game.diff)
        row.addWidget(self.diff_seg)
        self.start_btn = PrimaryPushButton("Start", c)
        self.start_btn.setMinimumWidth(110)
        self.start_btn.clicked.connect(self._toggle)
        row.addWidget(self.start_btn)
        c.box.addLayout(row)
        row = QHBoxLayout()
        row.setSpacing(10)
        row.addWidget(BodyLabel("You play", c))
        self.part_seg = SegmentedWidget(c)
        for k, name in PARTS.items():
            self.part_seg.addItem(k, name, onClick=lambda *_, k=k: self.game.set_part(k))
        self.part_seg.setCurrentItem(self.game.part)
        row.addWidget(self.part_seg)
        self.part_text = CaptionLabel("", c)
        self.part_text.setWordWrap(True)
        row.addWidget(self.part_text, 1)
        c.box.addLayout(row)
        self.how = BodyLabel(HOW[self.game.mode], c)
        self.how.setWordWrap(True)
        c.box.addWidget(self.how)
        rules = CaptionLabel(RULES, c)
        rules.setWordWrap(True)
        c.box.addWidget(rules)
        v.addWidget(c)

        # timing
        c = card("Timing", self)
        row = QHBoxLayout()
        row.setSpacing(10)
        t = BodyLabel("If the notes reach the line before or after you hear them, move this until they land on the "
                      "sound. The timing check does it for you: tap any pad on the beat, 16 times.", c)
        t.setWordWrap(True)
        row.addWidget(t, 1)
        self.off_val = BodyLabel("", c)
        self.off_val.setFixedWidth(64)
        self.off_val.setAlignment(Qt.AlignRight | Qt.AlignVCenter)
        row.addWidget(self.off_val)
        self.off_slider = Slider(Qt.Horizontal, c)
        self.off_slider.setRange(-250, 250)
        self.off_slider.setFixedWidth(220)
        self.off_slider.setValue(int(round(float(settings.get("game_offset_ms", 0.0)))))
        self.off_slider.valueChanged.connect(self._set_offset)
        row.addWidget(self.off_slider)
        self.calib_btn = PushButton("Timing check", c)
        self.calib_btn.clicked.connect(self._calibrate)
        row.addWidget(self.calib_btn)
        c.box.addLayout(row)
        row = QHBoxLayout()
        row.setSpacing(10)
        row.addWidget(BodyLabel("Follow my playing", c))
        self.auto_sw = self._switch(c, "game_auto_offset", False,
                                    "Early or late every time is the sound's delay, not you: the timing follows it slowly")
        row.addWidget(self.auto_sw)
        row.addStretch(1)
        c.box.addLayout(row)
        v.addWidget(c)

        # sound
        c = card("Sound", self)
        t = BodyLabel("A hit plays its note: the tune's own note where RAVE knows it, a drum for a drum hit. A pad with no "
                      "note under it is a dull thud. Auto picks the instrument that fits the song (guitar for rock, synth "
                      "for electronic, bass for hip-hop, keys for the rest) and plays drum hits as drums.", c)
        t.setWordWrap(True)
        c.box.addWidget(t)
        row = QHBoxLayout()
        row.setSpacing(10)
        row.addWidget(BodyLabel("The pads play", c))
        self.sound_box = ComboBox(c)
        self._sounds = ["off"] + list(INSTRUMENTS)
        self.sound_box.addItems(["Off"] + list(INSTRUMENTS.values()))
        cur = settings.get("game_sound") or "auto"
        self.sound_box.setCurrentIndex(self._sounds.index(cur) if cur in self._sounds else 1)
        self.sound_box.currentIndexChanged.connect(self._set_sound)
        self.sound_box.setFixedWidth(130)
        row.addWidget(self.sound_box)
        row.addSpacing(18)
        row.addWidget(BodyLabel("Volume", c))
        self.vol_slider = Slider(Qt.Horizontal, c)
        self.vol_slider.setRange(0, 100)
        self.vol_slider.setFixedWidth(180)
        self.vol_slider.setValue(int(settings.get("game_sound_vol", 60)))
        self.vol_slider.valueChanged.connect(self._set_sound_vol)
        row.addWidget(self.vol_slider)
        row.addStretch(1)
        c.box.addLayout(row)
        # Surge XT: its patches play the notes
        row = QHBoxLayout()
        row.setSpacing(10)
        row.addWidget(BodyLabel("Surge XT plays the notes", c))
        self.surge_sw = SwitchButton(c)
        self.surge_sw.setOnText("")
        self.surge_sw.setOffText("")
        self.surge_sw.setChecked(bool(settings.get("game_surge", True)))
        self.surge_sw.setToolTip("With the free Surge XT synth installed, its patches play the notes: real-sounding drums, "
                                 "guitar, keys and bass. RAVE renders them before they are played, so the timing "
                                 "stays the same")
        self.surge_sw.checkedChanged.connect(self._set_surge)
        row.addWidget(self.surge_sw)
        self.surge_note = CaptionLabel("", c)
        row.addWidget(self.surge_note, 1)
        c.box.addLayout(row)
        row = QHBoxLayout()
        row.setSpacing(10)
        row.addWidget(BodyLabel("Patch for", c))
        self.patch_box = ComboBox(c)
        self.patch_box.addItems([surge.NAMES[n] for n in surge.SOUNDS])
        self.patch_box.setFixedWidth(150)
        self.patch_box.currentIndexChanged.connect(lambda _i: self._show_patch())
        row.addWidget(self.patch_box)
        self.patch_name = BodyLabel("", c)
        row.addWidget(self.patch_name, 1)
        self.patch_btn = PushButton("Change…", c)
        self.patch_btn.clicked.connect(self._pick_patch)
        row.addWidget(self.patch_btn)
        self.patch_reset = PushButton("Default", c)
        self.patch_reset.clicked.connect(lambda: self._put_patch(None))
        row.addWidget(self.patch_reset)
        c.box.addLayout(row)
        self._surge_missing = surge.missing()
        self._show_patch()
        row = QHBoxLayout()
        row.setSpacing(10)
        row.addWidget(BodyLabel("The music dips when you miss", c))
        self.duck_sw = self._switch(c, "game_duck", True,
                                    "A missed note turns the music player down in Windows' volume mixer (only that "
                                    "program), two in a row nearly all the way; your next hits bring it back. One player only")
        row.addWidget(self.duck_sw)
        self.duck_note = CaptionLabel("", c)
        row.addWidget(self.duck_note, 1)
        c.box.addLayout(row)
        v.addWidget(c)

        # practice
        c = card("Practice", self)
        row = QHBoxLayout()
        row.setSpacing(10)
        self.loop_text = BodyLabel("", c)
        self.loop_text.setWordWrap(True)
        row.addWidget(self.loop_text, 1)
        self.loop_btn = PushButton("Loop this part", c)
        self.loop_btn.clicked.connect(self._practice)
        row.addWidget(self.loop_btn)
        c.box.addLayout(row)
        row = QHBoxLayout()
        row.setSpacing(10)
        row.addWidget(BodyLabel("Let RAVE play", c))
        self.auto_play_sw = self._switch(c, "game_autoplay", False,
                                         "RAVE hits every note itself, on time, with the sounds and the lights: hear and "
                                         "see how a song goes before you play it. No best score while it plays")
        row.addWidget(self.auto_play_sw)
        row.addStretch(1)
        c.box.addLayout(row)
        v.addWidget(c)

        # the songs
        c = card("Songs RAVE knows", self)
        self.table = TableWidget(c)
        self.table.setColumnCount(5)
        self.table.setHorizontalHeaderLabels(["Song", "Length"] + [DIFFS[k]["name"] for k in DIFF_KEYS])
        self.table.verticalHeader().hide()
        self.table.setEditTriggers(TableWidget.EditTrigger.NoEditTriggers)
        self.table.setSelectionMode(TableWidget.SelectionMode.NoSelection)
        self.table.setBorderVisible(False)
        hh = self.table.horizontalHeader()
        hh.setSectionResizeMode(0, QHeaderView.ResizeMode.Stretch)
        for i in range(1, 5):
            hh.setSectionResizeMode(i, QHeaderView.ResizeMode.ResizeToContents)
        self.table.setMinimumHeight(340)
        self.songs_note = CaptionLabel("", c)
        c.box.addWidget(self.songs_note)
        c.box.addWidget(self.table)
        v.addWidget(c)
        v.addStretch(1)
        self.songs_ready.connect(self._got_songs)
        self._set_offset(self.off_slider.value(), store=False)

    def _switch(self, parent, key: str, default: bool, tip: str) -> SwitchButton:
        sw = SwitchButton(parent)
        sw.setOnText("")
        sw.setOffText("")
        sw.setChecked(bool(self.settings.get(key, default)))
        sw.setToolTip(tip)

        def changed(on):
            self.settings[key] = bool(on)
            self.save()
        sw.checkedChanged.connect(changed)
        return sw

    def _set_sound(self, i: int):
        self.settings["game_sound"] = self._sounds[max(0, min(len(self._sounds) - 1, i))]
        self.save()
        g = self.game
        if g.on and g.chart is not None and self.settings["game_sound"] != "off":
            g._get_sound()
            g._prepare_sound(g.chart)

    def _set_sound_vol(self, x: int):
        self.settings["game_sound_vol"] = int(x)
        self.save()

    def _set_surge(self, on: bool):
        self.settings["game_surge"] = bool(on)
        self.save()
        self._surge_missing = surge.missing()
        self.game.sync_surge()
        self._show_patch()

    def _patch_sound(self) -> str:
        return surge.SOUNDS[max(0, min(len(surge.SOUNDS) - 1, self.patch_box.currentIndex()))]

    def _show_patch(self):
        name = self._patch_sound()
        chosen = self.settings.get("game_surge_patches") or {}
        path = surge.patch_for(name, chosen)
        own = bool(chosen.get(name)) and path == chosen.get(name)
        self.patch_name.setText((os.path.splitext(os.path.basename(path))[0] + ("" if own else " (default)"))
                                if path else "No patch found")
        usable = bool(self.settings.get("game_surge", True)) and not self._surge_missing
        for w in (self.patch_box, self.patch_btn):
            w.setEnabled(usable)
        self.patch_reset.setEnabled(usable and own)

    def _pick_patch(self):
        name = self._patch_sound()
        cur = surge.patch_for(name, self.settings.get("game_surge_patches"))
        start = os.path.dirname(cur) if cur else next(iter(surge.data_dirs()), "")
        path, _ = QFileDialog.getOpenFileName(self, f"Surge XT patch for {surge.NAMES[name].lower()}", start,
                                              "Surge XT patches (*.fxp)")
        if not path:
            return
        try:
            surge.state_for(path)                          # a Surge patch at all?
        except Exception:
            self.patch_name.setText("That file is not a Surge XT patch")
            return
        self._put_patch(os.path.normpath(path))

    def _put_patch(self, path):
        self.game.set_surge_patch(self._patch_sound(), path)
        self.save()
        self._show_patch()

    # ------------------------------------------------------------------ actions
    def _toggle(self):
        g = self.game
        if g.on:
            g.stop()
        else:
            g.start(g.diff, g.mode)
            self.show_game()
        self.refresh(True)

    def _set_mode(self, k: str):
        self.game.set_mode(k)
        self.settings["game_mode"] = k
        self.how.setText(HOW[k])
        self._table_key = None
        self.save()

    def _set_diff(self, k: str):
        self.game.set_diff(k)
        self.settings["game_diff"] = k
        self.save()

    def _set_offset(self, x: int, store: bool = True):
        self.off_val.setText(f"{x:+d} ms")
        if store and int(round(float(self.settings.get("game_offset_ms", 0.0)))) != x:
            self.settings["game_offset_ms"] = float(x)
            self.game.dirty = True

    def _calibrate(self):
        g = self.game
        if g.calib is not None:
            g.calibrate(False)
            return
        if not g.on:
            g.start(g.diff, g.mode)
        g.calibrate(True)
        self.show_game()

    def _practice(self):
        g = self.game
        if g.loop is not None:
            g.practice(False)
        elif not g.practice(True):
            self.loop_text.setText("Start the game and a learned song first; then this loops the part that is playing.")

    # ------------------------------------------------------------------ what it shows
    def load_songs(self):
        if self._loading:
            return
        self._loading = True
        threading.Thread(target=lambda: self.songs_ready.emit(learned_songs()), daemon=True).start()

    def _got_songs(self, songs: list):
        self._loading = False
        if songs != self._songs:
            self._songs = songs
            self.refresh(True)

    def showEvent(self, e):
        super().showEvent(e)
        self.load_songs()

    def refresh(self, slow: bool = False):
        g = self.game
        self.start_btn.setText("Stop" if g.on else "Start")
        if not slow:
            return
        title = g.chart.title if g.chart is not None else ""
        st = {"idle": "The game is off. Start it, then play a song RAVE has learned: its tune and its drums become the "
                      "notes, over the light wall on the Visualizer page.",
              "waiting": "Waiting for a song RAVE knows.",
              "unknown": "RAVE hears this song for the first time. Let it play through once; next time it is a game.",
              "paused": f"Paused: {title}",
              "playing": f"Playing {title}" if title and len(g.chart.t) else "That was the song. The next one starts a new round.",
              }.get(g.status, "")
        if g.on and g.calib is not None:
            st = "Timing check: tap any pad on the beat of the song."
        if self.status.text() != st:
            self.status.setText(st)
        if self.mode_seg.currentRouteKey() != g.mode:
            self.mode_seg.setCurrentItem(g.mode)
            self.how.setText(HOW[g.mode])
        if self.diff_seg.currentRouteKey() != g.diff:
            self.diff_seg.setCurrentItem(g.diff)
        if self.part_seg.currentRouteKey() != g.part:
            self.part_seg.setCurrentItem(g.part)
        pt = ("The drum kit is always the drums." if g.mode == "kit" else
              {"auto": "The tune, on the instrument that fits the song: guitar for rock and metal, keys for classical and "
                       "pop. Electronic and hip-hop are their drums, and the tune where one stands out. The keys always "
                       "play the tune.",
               "tune": "The notes follow the tune all the way: the guitar, the keys, the voice. Drums only fill the gaps.",
               "drums": "The notes follow the kick, snare and hi-hat."}[g.part])
        if g.on and g.chart is not None and len(g.chart.t):
            sg = g._song
            pt = f"Now: {g.playing().lower()}. " + ("" if g.chart.led < 0.2 or getattr(sg, "tone", None) is not None else
                                                     "This song has no stored notes yet (they come when it has played "
                                                     "once more), so the tune is a rough guess. ") + pt
        if self.part_text.text() != pt:
            self.part_text.setText(pt)
        ms = int(round(float(self.settings.get("game_offset_ms", 0.0))))
        if self.off_slider.value() != ms and not self.off_slider.isSliderDown():
            self.off_slider.blockSignals(True)
            self.off_slider.setValue(ms)
            self.off_slider.blockSignals(False)
            self._set_offset(ms, store=False)
        self.calib_btn.setText("Stop the check" if g.calib is not None else "Timing check")
        cur = self.settings.get("game_sound") or "auto"
        if cur in self._sounds and self._sounds[self.sound_box.currentIndex()] != cur:
            self.sound_box.blockSignals(True)             # (no sound device: the game switched it off)
            self.sound_box.setCurrentIndex(self._sounds.index(cur))
            self.sound_box.blockSignals(False)
        snd = g.sound
        sb = snd.surge if snd is not None else None
        sn = (self._surge_missing if self._surge_missing else
              "" if not self.settings.get("game_surge", True) else
              sb.error if sb is not None and sb.error else
              "Loading Surge XT…" if sb is not None and not sb.ready else
              "Surge XT plays the notes." if sb is not None else "Surge XT plays the notes once the game starts.")
        if self.surge_note.text() != sn:
            self.surge_note.setText(sn)
        vol = g.volume
        dn = ("Not with two players." if g.mode == "duel" else
              "Needs the pycaw package (pip install pycaw)." if vol is not None and not vol.ok else
              f"Turning down: {vol.found}" if vol is not None and vol.found else "")
        if self.duck_note.text() != dn:
            self.duck_note.setText(dn)
        if g.loop is not None:
            a, b = g.loop
            lt = (f"Looping {int(a) // 60}:{int(a) % 60:02d} – {int(b) // 60}:{int(b) % 60:02d}. At the end of the part "
                  "RAVE asks the player to jump back. No best score while practising.")
        else:
            lt = ("Loops the part of the song that is playing, so you can learn it. It needs a player that lets RAVE "
                  "jump back in the song (Spotify does).")
        if self.loop_text.text() != lt and not (g.loop is None and self.loop_text.text().startswith("Start the game")):
            self.loop_text.setText(lt)
        self.loop_btn.setText("Stop looping" if g.loop is not None else "Loop this part")
        key = (len(self._songs), g.mode, json.dumps(g.scores.data, sort_keys=True))
        if key != self._table_key:
            self._table_key = key
            self._fill()

    def _fill(self):
        g = self.game
        songs = self._songs
        self.songs_note.setText(f"{len(songs)} songs  ·  best scores for {MODES[g.mode]['name']}"
                                + ("  ·  two players keep no best scores" if g.mode == "duel" else ""))
        # only what changed is touched, and the columns measure themselves once at the end: with
        # columns that fit their contents, every new cell of a table on screen measures the whole
        # column again (171 songs: ten seconds of nothing)
        hh = self.table.horizontalHeader()
        self.table.setUpdatesEnabled(False)
        for i in range(1, 5):
            hh.setSectionResizeMode(i, QHeaderView.ResizeMode.Fixed)
        try:
            if self.table.rowCount() != len(songs):
                self.table.setRowCount(len(songs))
            for r, s in enumerate(songs):
                sec = int(s["seconds"])
                cells = [s["title"], f"{sec // 60}:{sec % 60:02d}"]
                for d in DIFF_KEYS:
                    e = g.scores.entry(s["key"], g.mode, d)
                    cells.append(f"{e.get('grade', '')}   {int(e.get('score', 0)):,}".replace(",", " ") if e else "–")
                for col, text in enumerate(cells):
                    it = self.table.item(r, col)
                    if it is None:
                        it = QTableWidgetItem(text)
                        if col:
                            it.setTextAlignment(int(Qt.AlignRight | Qt.AlignVCenter))
                        self.table.setItem(r, col, it)
                    elif it.text() != text:
                        it.setText(text)
        finally:
            for i in range(1, 5):
                hh.setSectionResizeMode(i, QHeaderView.ResizeMode.ResizeToContents)
            self.table.setUpdatesEnabled(True)
