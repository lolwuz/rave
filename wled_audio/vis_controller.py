"""What the Visualizer page does, without the page: the render window, the look that is on
screen (and Auto, which picks one per song), the light wall's pattern, fullscreen on one
or all displays, HDR, and the status line. The page itself is QML (VisualizerPage.qml);
it embeds `window` and calls the slots here."""
from __future__ import annotations

import time

from PySide6.QtCore import Property, QObject, Slot
from PySide6.QtGui import QGuiApplication

from .game import DIFF_KEYS
from .visualizer import (CALM_LOOKS, LOOK_KEYS, LOOKS, WALL_KEYS, VisState, VisWindow, WallShow, screen_key,
                         screen_label)


class VisController(QObject):
    def __init__(self, backend, parent=None):
        super().__init__(parent)
        self.backend = backend
        self.settings = backend.settings
        self.state = VisState()
        self.fs: list[VisWindow] = []
        if self.settings.get("vis_look") not in LOOK_KEYS:
            self.settings["vis_look"] = LOOK_KEYS[0]
        # the look on screen follows the chosen one through a short dip to black
        self._shown, self._pending = self.settings["vis_look"], None
        self._switch_t, self._in_t, self.look_epoch = 0.0, -1e9, 0
        self.wall_show = WallShow()                # what the light wall plays
        # Auto: a look per song, a new one on every drop and on a chorus now and then
        self._a_song, self._a_drops, self._a_peaks, self._a_n, self._a_t = -1, 0, 0, 0, -1e9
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
    def look_index(self) -> int:
        return LOOK_KEYS.index(self.settings.get("vis_look", LOOK_KEYS[0]))

    def set_look(self, key: str):
        if key not in LOOK_KEYS:
            return
        self.backend.put("vis_look", key)
        if key != self._shown or self._pending is not None:
            if self._pending is None:
                self._switch_t = time.perf_counter()
            self._pending = key

    @Slot(str)
    def pick_look(self, key: str):
        """You chose a look yourself: Auto steps aside."""
        self.set_auto(False)
        self.set_look(key)

    def step_look(self, d: int):
        i = d - 100 if d >= 100 else (self.look_index() + d) % len(LOOKS)
        if 0 <= i < len(LOOKS):
            self.pick_look(LOOK_KEYS[i])

    def auto_wanted(self) -> bool:
        return bool(self.settings.get("vis_auto", False))

    def set_auto(self, on):
        self.backend.put("vis_auto", bool(on))
        if on:
            self._a_song = -1                         # choose for the song that is playing

    def _auto(self, now: float):
        st = self.state
        go = False
        if st.song_id != self._a_song:                # a new song: its own first look
            self._a_song, self._a_n, go = st.song_id, 0, True
        elif st.drops != self._a_drops:               # every drop
            go = True
        elif st.peak_parts != self._a_peaks and now - self._a_t > 24.0:   # a chorus, if the look has had its time
            go = True
        self._a_drops, self._a_peaks = st.drops, st.peak_parts
        if go:
            import random
            pool = CALM_LOOKS if st.calm else LOOK_KEYS
            order = random.Random(st.seed).sample(pool, len(pool))   # the same song, the same looks
            self._a_n, self._a_t = self._a_n + 1, now
            self.set_look(order[(self._a_n - 1) % len(order)])

    def look_state(self, now: float):
        """(look index, brightness 0..1, epoch) for this frame. A change of look dips to black,
        swaps (the epoch steps, so the windows clear their trails) and comes back up."""
        g = self.state.game
        if g is not None and g.on:                    # the pad game plays in front of the light wall
            if self._shown != "wall" and self._pending != "wall":
                self._pending, self._switch_t = "wall", now
        elif self._pending is None and self._shown != self.settings["vis_look"]:
            self._pending, self._switch_t = self.settings["vis_look"], now
        elif self.auto_wanted() and self._pending is None:
            self._auto(now)
        if self._pending is not None:
            a = (now - self._switch_t) / 0.16
            if a < 1.0:
                return LOOK_KEYS.index(self._shown), 1.0 - a, self.look_epoch
            self._shown, self._pending, self._in_t = self._pending, None, now
            self.look_epoch += 1
        return LOOK_KEYS.index(self._shown), min(1.0, (now - self._in_t) / 0.3), self.look_epoch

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
        if self.settings.get("vis_look") != "wall" or self.auto_wanted():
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

    # ------------------------------------------------------------------ HDR, displays
    def hdr_wanted(self) -> bool:
        return bool(self.settings.get("vis_hdr", True))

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

    def set_style(self, lut, brightness):
        self.state.set_style(lut, brightness)

    def _failed(self, msg: str):
        self.backend.live("v_fail_text", msg + ".\nThe LED strip and the rest of RAVE keep working.")
        self.backend.live("v_failed", True)
        self.backend.live("v_info", "GPU renderer unavailable")

    def refresh_info(self):
        w = self.fs[0] if self.fs else self.win
        if w.error or w.rhi is None:
            return
        if w.hdr:
            out = f"HDR  ·  SDR white {w.white_nits:.0f} nits  ·  peak {w.peak_nits:.0f} nits"
        elif self.hdr_wanted() and w.peak_nits:
            out = "SDR (the display didn't accept HDR)"
        else:
            out = "SDR" + ("  ·  HDR off" if not self.hdr_wanted() else "")
        where = f"fullscreen on {len(self.fs)} display{'s' if len(self.fs) > 1 else ''}  ·  " if self.fs else ""
        self.backend.live("v_info", f"Direct3D 11  ·  {out}  ·  {where}{w.fps:.0f} fps  ·  "
                                    f"{w.cpu_ms:.2f} ms CPU per frame")

    def shutdown(self):
        self.leave_fullscreen()
        self.win.active = False
        self.win.release()
