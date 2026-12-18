"""What the Visualizer page does, without the page: the render window, the look that is on
screen (and Auto, which follows the song's sections), the light wall's pattern, fullscreen on one
or all displays, HDR, and the status line. The page itself is QML (VisualizerPage.qml);
it embeds `window` and calls the slots here."""
from __future__ import annotations

import random

from PySide6.QtCore import Property, QObject, Slot
from PySide6.QtGui import QGuiApplication

from .game import DETAILED, DIFF_KEYS
from .visualizer import (CALM_LOOKS, LOOK_KEYS, LOOKS, WALL_KEYS, VisState, VisWindow, WallShow, screen_key,
                         screen_label)


def auto_look(st: VisState, role: str) -> str:
    """Give the song a recurring verse and chorus, with a different pattern for the drop."""
    if role in ("verse", "bridge", "breakdown") and getattr(st, "performance", None) and st.position is not None:
        line = st.performance
        # Choose on entry to a part, never on a single loud note.
        section = line.structure.at(st.position)
        start = section.start if section else st.position
        end = min(start+8, section.end if section else line.end)
        if end-start >= 4 and len(line.bass.between(start, end)) >= 2.4*(end-start):
            return "bass"
    rng = random.Random(st.seed)
    if st.calm:
        rest, chorus = rng.sample(["horizon", "stage", "afterimage", "nebula"], 2)
        verse = rng.choice([k for k in CALM_LOOKS if k not in (rest, chorus)])
        drop = chorus
    else:
        # A consistent place to return to, with a more adventurous
        # change of scale reserved for the strongest passage.
        if st.genre in ("rock", "metal"):
            verses = ("eq", "curtain", "scope", "liquid", "floor")
            choruses = ("horizon", "nebula", "wall", "tunnel", "afterimage")
            peaks = ("burst", "arena", "horizon", "ferrofluid", "wall")
        elif st.genre in ("pop", "latin", "hiphop"):
            verses = ("eq", "curtain", "scope", "stage")
            choruses = ("afterimage", "wall", "horizon", "nebula")
            peaks = ("wall", "burst", "nebula", "horizon", "prism")
        elif st.genre in ("acoustic", "classical", "jazz", "chill"):
            verses = ("eq", "scope", "liquid", "afterimage", "floor")
            choruses = ("stage", "horizon", "nebula")
            peaks = ("nebula", "ferrofluid", "horizon", "stage")
        else:
            verses = ("eq", "floor", "hive", "curtain", "scope", "liquid")
            choruses = ("stage", "tunnel", "horizon", "wall", "afterimage", "nebula")
            peaks = ("arena", "tunnel", "wall", "prism", "afterimage", "nebula", "ferrofluid", "burst")
        verse, chorus = rng.choice(verses), rng.choice(choruses)
        drop = rng.choice([k for k in peaks if k != chorus])
        rest = rng.choice([k for k in ("stage", "horizon", "afterimage", "nebula")
                           if k not in (verse, chorus, drop)])
    return {"intro": rest, "breakdown": rest, "chorus": chorus, "drop": drop}.get(role, verse)


class VisController(QObject):
    def __init__(self, backend, parent=None):
        super().__init__(parent)
        self.backend = backend
        self.settings = backend.settings
        self.state = VisState()
        self.fs: list[VisWindow] = []
        self._last_output = ""
        if self.settings.get("vis_look") not in LOOK_KEYS:
            self.settings["vis_look"] = LOOK_KEYS[0]
        if self.settings.get("game_look", "mode") not in ("mode", "follow", *LOOK_KEYS):
            backend.put("game_look", "mode")
        self._shown = self.settings["vis_look"]
        self._in_t, self._fade_s, self.look_epoch = -1e9, 0.4, 0
        self.wall_show = WallShow()                # what the light wall plays
        self._a_song, self._a_drops, self._a_parts, self._a_t = -1, 0, 0, -1e9
        self._a_bar = 0.0
        self._a_hold = 0
        self._a_revisit = False
        self._screens = []
        self.win = VisWindow(self)
        self.win.toggle_fullscreen.connect(self.toggle_fullscreen)
        self.win.step_look.connect(self.step_look)
        self.win.failed.connect(self._failed)
        self._fill_displays()
        app = QGuiApplication.instance()
        app.screenAdded.connect(lambda *_: self._fill_displays())
        app.screenRemoved.connect(lambda *_: self._fill_displays())

    @Property(QObject, constant=True)
    def window(self):
        return self.win

    # ------------------------------------------------------------------ looks
    def _game_background(self):
        """None lets the regular visualizer (including Auto) run unchanged."""
        g = self.state.game
        if g is None or not g.on:
            return None
        choice = self.settings.get("game_look", "mode")
        if choice == "follow":
            return None
        if choice in LOOK_KEYS:
            return choice
        return "bass" if g.mode in DETAILED else "wall"

    def look_index(self) -> int:
        return LOOK_KEYS.index(self._game_background() or self.settings["vis_look"])

    @Slot(str)
    def pick_game_look(self, key: str):
        if key in ("mode", "follow", *LOOK_KEYS) and key != self.settings.get("game_look"):
            self.backend.put("game_look", key)
            self.backend.save()

    def set_look(self, key: str):
        if key not in LOOK_KEYS:
            return
        self.backend.put("vis_look", key)

    def _switch(self, key: str, now: float, cut: bool = False):
        if self._shown != key:
            self.look_epoch += 1
            self._shown, self._in_t = key, now
            st = self.state
            # One beat for a handover, a longer dissolve for quiet music.
            self._fade_s = max(0.30, min(0.92, (90 if st.calm else 60) / max(40, st.bpm)))
        if cut:
            self._in_t = -1e9

    @Slot(str)
    def pick_look(self, key: str):
        """During play, the look buttons and shortcuts only change the background."""
        if self.state.game is not None and self.state.game.on:
            self.pick_game_look(key)
            return
        self.set_auto(False)
        self.set_look(key)

    def step_look(self, d: int):
        i = d - 100 if d >= 100 else (self.look_index() + d) % len(LOOKS)
        if 0 <= i < len(LOOKS):
            self.pick_look(LOOK_KEYS[i])

    def auto_wanted(self) -> bool:
        return self._game_background() is None and bool(self.settings.get("vis_auto", False))

    @Slot(bool)
    def set_auto(self, on):
        self.backend.put("vis_auto", bool(on))
        if on:
            if self._game_background() is not None:
                self.pick_game_look("follow")
            self._a_song = -1                         # choose for the song that is playing

    def _auto(self, now: float):
        st = self.state
        if not st.fed or not st.music or not st.live_to:
            return
        new = st.song_id != self._a_song
        drop = st.drops != self._a_drops and now - st.drop_t < 0.4
        soften = st.calm and self._shown not in CALM_LOOKS and self._shown != "bass"
        bar = 60.0 * st._bar_len / max(st.bpm, 40.0)
        if not (new or drop or soften or self._a_parts != st.parts):
            # A verse may have started during a short drop's hold. Reconsider
            # it on the next downbeat, or by time if the grid has gone away.
            if not self._a_revisit or 0.12 < now - st.down_t < 1.5 * bar:
                return
        self._a_revisit = False
        self._a_song, self._a_drops, self._a_parts = st.song_id, st.drops, st.parts
        role = "drop" if drop else st.role
        peak = role in ("drop", "chorus")
        # A build keeps the same scenery as it winds up. Leave fills and short
        # bridges to the lights, and keep the first bars of a drop together.
        if not (new or soften or role == "drop"):
            if (role in ("build", "idle", "") or 0 < st.part_len < 1.85 * bar
                    or 0 <= st.part_left < 1.85 * bar):
                return
            elapsed = st.bar_at(now) - self._a_bar
            if elapsed < 0 or now - st.down_t >= 1.5 * bar:
                elapsed = (now - self._a_t) / bar
            if elapsed < max(self._a_hold, 2 if peak else 4) - 0.08:
                self._a_revisit = True
                return
        key = auto_look(st, role)
        if key == self._shown and not (new or drop):
            return  # same scenery: don't restart the hold and miss the next chorus
        self.set_look(key)
        # A peak can interrupt a dissolve. Don't soften the first hit.
        self._switch(key, now, cut=peak and not st.calm)
        self._a_t, self._a_bar = now, st.bar_at(now)
        self._a_hold = 4 if role == "drop" else 0

    def look_state(self, now: float):
        """(incoming look, mix, epoch) shared by all displays. The GPU keeps
        both looks reacting to the music for the duration of a handover."""
        background = self._game_background()
        if background is not None:
            self._switch(background, now)
        else:
            if self.auto_wanted():
                self._auto(now)
            self._switch(self.settings["vis_look"], now)
        mix = min(1.0, max(0.0, (now - self._in_t) / self._fade_s))
        return LOOK_KEYS.index(self._shown), mix, self.look_epoch

    # ------------------------------------------------------------------ the light wall's patterns
    def wall_key(self) -> str:
        k = self.settings.get("vis_wall", "auto")
        return k if k == "auto" or k in WALL_KEYS else "auto"

    def wall_state(self, now: float) -> tuple:
        """The light wall for this frame: (pattern, the one that is leaving, how far the
        hand-over is, its kind). The show picks for itself; a pattern you chose flows in too."""
        k = self.wall_key()
        if k == "auto":
            self.wall_show.run(self.state, now)
        else:
            self.wall_show.solo(WALL_KEYS.index(k), self.state, now)
        st = self.wall_show.state(now)
        g = self.state.game
        if g is not None and g.on:
            # the pad game: the wall plays along with the player. A long run (and show time above
            # all) makes it fuller and richer in colour, a broken run dips it for a moment
            st = list(st)
            st[4] = float(min(1.0, st[4] * (0.7 + 0.5 * g.heat) + 0.25 * g.heat))
            st[7] = float(max(st[7] * (0.6 + 0.4 * g.heat), g.heat))
            st[9] = float(max(st[9], 0.45 * g.dip))
            st = tuple(st)
        return st

    def wall_index(self) -> int:
        return self.wall_show.cur

    @Slot(str)
    def set_wall(self, key: str):
        """You chose what the wall plays: show the wall."""
        if key != "auto" and key not in WALL_KEYS:
            return
        self.backend.put("vis_wall", key)
        if self.look_index() != LOOK_KEYS.index("wall") or self.auto_wanted():
            self.pick_look("wall")

    def step_wall(self):
        self.set_wall(WALL_KEYS[(self.wall_index() + 1) % len(WALL_KEYS)])

    @Slot()
    def focus(self):
        """Keys go to the picture (looks, fullscreen, the pad game's D F J K)."""
        if not self.fs and self.win.isVisible():
            self.win.requestActivate()

    # ------------------------------------------------------------------ the pad game
    @Slot()
    def toggle_game(self):
        g = self.state.game
        if g is None:
            return
        if g.on:
            g.stop()
        else:
            d = self.settings.get("game_diff", "normal")
            g.start(d if d in DIFF_KEYS else "normal")
        self.backend.live("g_on", bool(g.on))

    def titles_wanted(self) -> bool:
        return bool(self.settings.get("vis_titles", True))

    def toggle_song_map(self):
        self.backend.put("vis_song_map", not self.settings.get("vis_song_map", False))

    # ------------------------------------------------------------------ HDR, displays
    def hdr_wanted(self) -> bool:
        return bool(self.settings.get("vis_hdr", True))

    def gaming_wanted(self) -> bool:
        return self.hdr_wanted() and bool(self.settings.get("vis_hdr10plus", True))

    def full_detail_wanted(self) -> bool:
        return bool(self.settings.get("vis_full_detail", True))

    def rebuild(self):
        for w in [self.win] + self.fs:
            w.rebuild()

    def _fill_displays(self):
        self._screens = list(QGuiApplication.screens())
        cur = self.settings.get("vis_display", "")
        names = ["Fullscreen on: this display"] + [f"Fullscreen on: {screen_label(s)}" for s in self._screens]
        if len(self._screens) > 1:
            names.append("Fullscreen on: all displays")
        idx = 0
        if cur == "all" and len(self._screens) > 1:
            idx = len(names) - 1
        else:
            for i, s in enumerate(self._screens):
                if screen_key(s) == cur:
                    idx = i + 1
        self.backend.live("v_displays", names)
        self.backend.live("v_display_index", idx)

    @Slot(int)
    def pick_display(self, idx: int):
        if idx <= 0:
            key = ""
        elif idx <= len(self._screens):
            key = screen_key(self._screens[idx - 1])
        else:
            key = "all"
        self.backend.put("vis_display", key)
        self.backend.live("v_display_index", max(0, idx))

    def _main_screen(self):
        w = self.backend.window
        return (w.screen() if w is not None else None) or QGuiApplication.primaryScreen()

    def _target_screens(self):
        cur = self.settings.get("vis_display", "")
        screens = list(QGuiApplication.screens())
        if cur == "all":
            return screens
        for s in screens:
            if screen_key(s) == cur:
                return [s]
        return [self._main_screen()]

    # ------------------------------------------------------------------ fullscreen
    @Slot()
    def toggle_fullscreen(self):
        if self.fs:
            self.leave_fullscreen()
        else:
            self.enter_fullscreen()

    def enter_fullscreen(self):
        if self.fs or self.win.error:
            return
        here = self._main_screen()
        targets = sorted(self._target_screens(), key=lambda s: s is not here)   # vsync on the app's display
        for i, s in enumerate(targets):
            w = VisWindow(self, fullscreen=True, vsync=(i == 0))
            w.setScreen(s)
            w.setGeometry(s.geometry())
            w.leave_fullscreen.connect(self.leave_fullscreen)
            w.toggle_fullscreen.connect(self.leave_fullscreen)
            w.step_look.connect(self.step_look)
            w.failed.connect(lambda msg: self.leave_fullscreen())
            self.fs.append(w)
            w.showFullScreen()
        if self.fs:
            self.fs[0].requestActivate()
        self.win.active = False                       # the small one rests meanwhile
        self.backend.live("v_fs", True)

    def leave_fullscreen(self):
        ws, self.fs = self.fs, []
        if not ws:
            return
        self._last_output = " + ".join(dict.fromkeys(w.last_output for w in ws if w.last_output))
        for w in ws:
            w.active = False
            w.hide()
            w.release()
            w.deleteLater()
        self.backend.live("v_fs", False)
        self.win.active = True
        self.win.requestUpdate()
        if self.backend.window is not None:
            self.backend.window.requestActivate()

    # ------------------------------------------------------------------ data + status
    def wants_data(self) -> bool:
        return bool(self.fs) or self.win.isExposed()

    def attach(self, frames, game=None):
        """The engine's frame queue (Engine.vis_frames) and its pad game."""
        self.state.source = frames
        self.state.game = game

    def _failed(self, msg: str):
        self.backend.live("v_fail_text", msg + ".\nThe LED strip and the rest of RAVE keep working.")
        self.backend.live("v_failed", True)
        self.backend.live("v_info", "GPU renderer unavailable")

    def refresh_info(self):
        for window in self.fs:
            window.gaming.verify()
        w = self.fs[0] if self.fs else self.win
        if w.error or w.rhi is None:
            return
        if w.hdr:
            mode = "HDR10+ Gaming" if w.gaming.active else "HDR"
            out = f"{mode}  ·  SDR white {w.white_nits:.0f} nits  ·  peak {w.peak_nits:.0f} nits"
        elif self.hdr_wanted() and w.peak_nits:
            out = "SDR (the display didn't accept HDR)"
        else:
            out = "SDR" + ("  ·  HDR off" if not self.hdr_wanted() else "")
        where = f"fullscreen on {len(self.fs)} display{'s' if len(self.fs) > 1 else ''}  ·  " if self.fs else ""
        if not self.fs and self._last_output:
            where = f"Last fullscreen {self._last_output}  ·  "
        detail = ""
        if w.pipe is not None and not w.pipe.light_size.isEmpty() and w.pipe.light_size != w.pipe.size:
            size = w.pipe.light_size
            detail = f"Effects {size.width()}×{size.height()}  ·  "
        hint = ""
        if self.settings.get("vis_song_map"):
            if self.state.game is not None and self.state.game.on:
                hint = "  ·  Song map hidden during pad game"
            elif self.settings.get("source") not in ("music", "both"):
                hint = "  ·  Switch to Music or Screen + music for the song map"
            elif self.state.timeline is None:
                hint = "  ·  Waiting for a learned song"
            elif self.state.map_pos is None:
                hint = "  ·  Finding song position…"
        self.backend.live("v_info", f"Direct3D 11  ·  {out}  ·  {where}{w.cpu_ms:.2f} ms CPU{hint}  ·  "
                                    f"{detail}{w.fps:.0f} fps")

    def shutdown(self):
        self.leave_fullscreen()
        self.win.active = False
        self.win.release()
