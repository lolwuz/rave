"""The bridge between the QML pages and the engine.

QML sees four things (context properties):

  S        the settings, as properties. A page binds to `S.brightness` and writes to it;
           the write lands in the settings dict and the engine picks it up. Settings that
           something else changes (a knob on the MIDI controller, the tray menu, the pad
           game) show up in S by themselves.
  L        everything the pages show that changes while RAVE runs: the texts, the lists,
           the small states. Filled from the UI timer, ten times a second.
  K        the fixed lists (styles, effects, palettes, looks...).
  backend  the actions: slots for the buttons, and the signals for toasts and dialogs.
           `vis`, `ctl` and `game` are the same for the Visualizer, Controller and Pad
           game pages.

The painted views (items.py) get their data straight from the timer here, at the rate
each one needs, and only while they are on screen."""
from __future__ import annotations

import sys
import threading
import time

import numpy as np
from PySide6.QtCore import QObject, QTimer, QUrl, Signal, Slot
from PySide6.QtGui import QAction, QActionGroup, QColor, QDesktopServices
from PySide6.QtQml import QQmlPropertyMap
from PySide6.QtWidgets import QApplication, QMenu, QSystemTrayIcon

from . import __version__, items, style, updates
from .audio import AudioCapture
from .effects import EFFECTS
from .engine import DEFAULTS, Engine, load_settings, save_settings
from .genre import GENRE_NAMES, GENRES, MODEL_SIZE_MB
from .icons import app_icon
from .items import fmt_time
from .palettes import PALETTES, label as palette_label
from .theme import ROLE_NAMES

SECTION_TXT = {"quiet": "Silence", "normal": "Groove", "breakdown": "Breakdown", "build": "Build-up", "drop": "Drop"}
# small coloured status dots for rich-text labels (online / offline / connecting)
DOT_ON = '<span style="color:#3fb950">&#9679;</span>&nbsp; '
DOT_OFF = '<span style="color:#f85149">&#9679;</span>&nbsp; '
DOT_WAIT = '<span style="color:#8b8b8b">&#9679;</span>&nbsp; '
POS_KEYS = ["bottom", "top", "mirror", "left", "right", "behind"]
EDGE_KEYS = ["", "bottom", "top", "left", "right"]
MODEL_KEYS = ["effnet", "maest", "clap", "ast"]
# settings the pages use that have no entry in the engine's defaults
EXTRA_DEFAULTS = {"vis_look": "arena", "vis_auto": False, "vis_titles": True, "vis_hdr": True, "vis_wall": "auto",
                  "vis_hdr10plus": True, "vis_display": "", "vis_song_map": False, "vis_full_detail": True,
                  "game_look": "mode", "check_updates": True}
_MISSING = object()
# what drives the lights: the title bar and the tray menu
POWER = (("music", "Music"), ("screen", "Screen"), ("both", "Screen + music"), ("midi", "MIDI"), ("off", "Off"))




def _opts(pairs) -> list:
    return [{"key": k, "text": t} for k, t in pairs]


def constants() -> dict:
    """The fixed lists the pages choose from."""
    from .game import DIFF_KEYS, DIFFS, MODE_KEYS, MODES, PARTS
    from .game_sound import INSTRUMENTS
    from .visualizer import LOOKS, WALLS
    from . import surge
    same = lambda names: _opts((n, n) for n in names)
    return {
        "version": __version__,
        "packaged": bool(getattr(sys, "frozen", False)),
        "power": _opts(POWER),
        "powerTips": {"screen": "Ambient light from the bottom of your screen",
                      "both": "Screen colours that move with the music",
                      "music": "Music light show",
                      "midi": "A dark stage that only your MIDI controller lights: pads, keys, wheels and knobs",
                      "off": "Stop sending; WLED goes back to its own state"},
        "modes": _opts((("auto", "Auto"), ("genre", "Style"), ("effect", "Effect"))),
        "modeHints": {"auto": "Recognises the song and runs its own show: colours, effects and cues per song part.",
                      "genre": "You pick the style; the show still follows each song.",
                      "effect": "One effect all the time; colours automatic or fixed."},
        "genres": _opts((g, GENRE_NAMES[g]) for g in GENRES),
        "effects": same(n for n in EFFECTS if n != "Idle Glow"),
        "palettes": [{"key": "", "text": "Automatic (per song)"}] + _opts((p, p.replace("_", " ")) for p in PALETTES),
        "silence": _opts((("handback", "Hand back to WLED"), ("idle", "Dim idle glow"), ("off", "Fade to black"))),
        "positions": ["Bottom · stage floor", "Top · truss above", "Copy · same as bottom",
                      "Left · left half of the show", "Right · right half of the show", "Behind · soft backlight"],
        "edges": ["Screen: automatic", "Screen: bottom", "Screen: top", "Screen: left", "Screen: right"],
        "follow": _opts((("follow", "Follow the show"), ("off", "Dark while RAVE runs"), ("leave", "Leave alone"))),
        "paces": _opts((("smooth", "Smooth · Zigbee, Hue, Z-Wave"), ("fast", "Fast · Wi-Fi bulbs"))),
        "models": _opts((("effnet", "Discogs-EffNet  (default, 400 styles)"),
                         ("maest", "MAEST  (most accurate, 30 s, 348 MB)"),
                         ("clap", "CLAP music  (free licence, 268 MB)"),
                         ("ast", "AudioSet AST  (old general model)"))),
        "looks": _opts(LOOKS),
        "gameLooks": _opts((("mode", "Mode default"), ("follow", "Follow visualizer"), *LOOKS)),
        "walls": [{"key": "auto", "text": "Wall: the show"}] + _opts((k, f"Wall: {n.lower()}") for k, n in WALLS),
        "diffs": _opts((k, DIFFS[k]["name"]) for k in DIFF_KEYS),
        "gameModes": _opts((k, MODES[k]["name"]) for k in MODE_KEYS),
        "parts": _opts(PARTS.items()),
        "sounds": [{"key": "off", "text": "Off"}] + _opts(INSTRUMENTS.items()),
        "patchSounds": [surge.NAMES[n] for n in surge.SOUNDS],
    }


class Backend(QObject):
    toast = Signal(str, str, str, int)             # kind (success / info / warning / error), title, text, ms
    pickLights = Signal("QVariantList")            # the Home Assistant lights to choose from
    goto = Signal(str)                             # show this page
    _checked = Signal(object, str)
    _fetched = Signal(object, str)
    _progress = Signal(int)

    def __init__(self, parent=None, run: bool = True):
        """run False: nothing is started and nothing is saved (the page tests use that)."""
        super().__init__(parent)
        self.run = run
        self.settings = load_settings()
        # RAVE starts with the screen ambient light on (keeps "Screen + music" if that was chosen)
        self.settings["streaming"] = True
        if self.settings.get("source") != "both":
            self.settings["source"] = "screen"
        if not run:
            self.settings["streaming"] = False
        for k, v in EXTRA_DEFAULTS.items():
            self.settings.setdefault(k, v)
        self.engine = Engine(self.settings)
        self.window = None                         # the QML window (app.py sets it)
        self.tray = None
        self.page = "home"
        self.devices = []
        self.monitors = []
        self._tick_n = 0
        self._timeline = None
        self._wled_seen = set()
        self._discovered = None
        self._discover_auto = False
        self._ha_pick_wait = None          # lights_seq the picker waits to pass (it opens when they arrive)
        self._ha_asked = False             # Connect opened the picker by itself once this session
        self._release = None
        self._update_busy = False
        self._shut = False
        self._quitting = False

        self.S = QQmlPropertyMap(self)
        self._s_cache: dict = {}
        self._sync_settings()
        self.S.valueChanged.connect(self._from_qml)
        self.L = QQmlPropertyMap(self)
        self._l_cache: dict = {}
        self._accent_lut = None              # the palette the accent was taken from
        for k, v in LIVE_DEFAULTS.items():
            self.live(k, v)
        self.K = constants()
        self.K["textScale"] = style.text_scale()
        # the defaults of what the pages set, for the folds' "changed" dot and Reset
        self.K["defaults"] = {k: v for k, v in {**DEFAULTS, **EXTRA_DEFAULTS}.items()
                              if isinstance(v, (bool, int, float, str))}
        self.K["defaults"]["game_sound"] = "auto"           # "" only means "not chosen yet"; the page shows Auto

        items.backend = self
        from .vis_controller import VisController
        from .bridge_controller import ControllerCtl
        from .bridge_game import GameCtl
        from .bridge_songs import SongLibrary
        self.vis = VisController(self, self)
        self.ctl = ControllerCtl(self, self)
        self.game = GameCtl(self, self)
        self.library = SongLibrary(self)
        self._handlers = {
            "source": lambda v: self._sync_power(),
            "streaming": lambda v: self._sync_power(),
            "genre_model": lambda v: self.engine.genre.switch_model(v),
            "midi": self.ctl.set_on,
            "vis_auto": self.vis.set_auto,
            "vis_hdr": lambda v: self.vis.rebuild(),
            "vis_hdr10plus": lambda v: self.vis.rebuild(),
            "vis_full_detail": lambda v: None,
            "vis_titles": lambda v: None,
            "vis_song_map": lambda v: None,
            "check_updates": lambda v: self.save(),
            "game_sound": self.game.sound_changed,
            "game_sound_vol": lambda v: self.save(),
            "game_surge": self.game.surge_changed,
            "game_auto_offset": lambda v: self.save(),
            "game_duck": lambda v: self.save(),
            "game_autoplay": lambda v: self.save(),
            "game_teach": lambda v: self.save(),
            "game_offset_ms": lambda v: setattr(self.engine.game, "dirty", True),
        }

        from .screen import list_monitors
        self.monitors = list_monitors()
        cur = self.settings.get("screen_monitor", "")
        idx = next((i for i, m in enumerate(self.monitors) if (cur and m["name"] == cur) or (not cur and m["primary"])), 0)
        self.live("s_monitors", [m["label"] for m in self.monitors] or ["No monitors found"])
        self.live("s_monitor_index", idx)
        from . import winstart
        self.live("st_autostart", bool(winstart.is_enabled()))

        self._load_devices(initial=True)
        self.engine.set_hosts(self.settings["hosts"]) if run else None
        self._update_strip_cards()
        self.vis.attach(self.engine.vis_frames, self.engine.game)
        self._sync_power()
        self.ctl.pick("pads", 0)
        self.timer = QTimer(self)
        self.timer.timeout.connect(self._tick)
        if run and self.K["packaged"]:
            self._checked.connect(self._on_checked)
            self._fetched.connect(self._on_fetched)
            self._progress.connect(self._on_progress)
            self.update_timer = QTimer(self)
            self.update_timer.timeout.connect(self._auto_check)
            self.update_timer.start(24 * 60 * 60 * 1000)
            updates.clean_up()
            QTimer.singleShot(5000, self._auto_check)
        if run:
            self.engine.start()
            self.timer.start(16)
        self._refresh_text(self.engine.features, self.engine.director._current_palette())

    # --------------------------------------------------------------------- the two maps
    def live(self, key: str, value):
        """A value the pages show. Only a change reaches QML."""
        if self._l_cache.get(key, _MISSING) != value:
            self._l_cache[key] = value
            self.L.insert(key, value)

    def put(self, key: str, value):
        """Change a setting from Python: the pages follow."""
        self.settings[key] = value
        if self._s_cache.get(key, _MISSING) != value:
            self._s_cache[key] = value
            self.S.insert(key, value)

    def _sync_settings(self):
        """Every plain setting (number, switch, text) into S; only what changed."""
        try:
            pairs = list(self.settings.items())
        except RuntimeError:                       # the engine added one this instant; next time
            return
        for k, v in pairs:
            if isinstance(v, (bool, int, float, str)) and not k.startswith("_"):
                old = self._s_cache.get(k, _MISSING)
                if old is _MISSING or old != v or type(old) is not type(v):
                    self._s_cache[k] = v
                    self.S.insert(k, v)

    def _from_qml(self, key: str, value):
        """A page wrote a setting."""
        old = self.settings.get(key, DEFAULTS.get(key))
        try:
            if isinstance(old, bool):
                value = bool(value)
            elif isinstance(old, int):
                value = int(round(float(value)))
            elif isinstance(old, float):
                value = float(value)
            elif isinstance(old, str):
                value = str(value)
        except (TypeError, ValueError):
            return
        if key in self.settings and self.settings[key] == value and type(self.settings[key]) is type(value):
            self._s_cache[key] = value
            return
        self.settings[key] = value
        self._s_cache[key] = value
        handler = self._handlers.get(key)
        if handler is not None:
            handler(value)
        else:
            self.engine.apply_settings()

    @Slot("QVariantList")
    def resetSettings(self, keys):
        """A fold's Reset: its settings back to their defaults."""
        for key in keys:
            if key in self.K["defaults"]:
                value = self.K["defaults"][key]
                self._from_qml(key, value)
                self.put(key, value)

    def save(self):
        if self.run:
            save_settings(self.settings)

    # --------------------------------------------------------------------- pages
    @Slot(str)
    def setPage(self, name: str):
        self.page = name
        if name == "game":
            self.game.load_songs()
        self._tick_n = (self._tick_n // 30) * 30 + 29      # its texts are fresh on the next tick

    # ---- title-bar selector: Music / Screen / Screen + music / MIDI / Off
    @Slot(str)
    def setPower(self, key: str):
        if key == "off":
            self.put("streaming", False)
        else:
            self.put("streaming", True)
            self.put("source", key)
        self._sync_power()

    def _power(self) -> str:
        if not self.settings.get("streaming", True):
            return "off"
        src = self.settings.get("source")
        return src if src in ("music", "midi", "both") else "screen"

    def _sync_power(self):
        self.live("power", self._power())
        self.live("h_music", self.settings.get("source", "music") not in ("screen", "midi"))
        self._sync_tray()

    # ---- now showing
    @Slot()
    def nextLook(self):
        d = self.engine.director
        if d.mode == "effect":
            names = [n for n in EFFECTS if n != "Idle Glow"]
            i = (names.index(d.lock_effect) + 1) % len(names) if d.lock_effect in names else 0
            self.put("lock_effect", names[i])
            self.engine.apply_settings()
        else:
            self.engine.do(d.next_look)

    @Slot()
    def nextPalette(self):
        d = self.engine.director
        if d.lock_palette:
            names = list(PALETTES)
            self.put("lock_palette", names[(names.index(d.lock_palette) + 1) % len(names)])
            self.engine.apply_settings()
        else:
            self.engine.do(d.new_colours)

    @Slot()
    def newTheme(self):
        self.engine.do(self.engine.director.new_theme)

    # ---- screen
    @Slot(int)
    def pickMonitor(self, idx: int):
        if 0 <= idx < len(self.monitors):
            m = self.monitors[idx]
            self.put("screen_monitor", "" if m["primary"] else m["name"])
            self.live("s_monitor_index", idx)
            self.engine.apply_settings()

    def strip_moved(self, host, edge, a, b, mirror):
        """A strip was dragged in the layout editor (Setup › Screen)."""
        st = self.settings
        st.setdefault("edges", {})[host] = edge
        st.setdefault("spans", {})[host] = [round(a, 4), round(b, 4)]
        st.setdefault("mirrors", {})[host] = bool(mirror)
        for t in self.engine.targets:
            if t.host == host:
                t.edge, t.span, t.mirror = edge, (a, b), bool(mirror)
        self._update_strip_cards()

    # ---- audio
    def _load_devices(self, initial=False):
        cap = self.engine.capture or AudioCapture()
        self.engine.capture = cap
        try:
            self.devices = cap.list_devices()
        except Exception:
            self.devices = []
        want = self.settings.get("device", "")
        dev = next((d for d in self.devices if d.name == want), None) if want else None
        if dev is None:
            dev = cap.device and next((d for d in self.devices if d.name == cap.device.name), None)
        if dev is None and initial:
            dev = cap.default_device(self.devices)
        self.live("d_devices", [d.label for d in self.devices] or ["No audio devices found"])
        self.live("d_device_index", self.devices.index(dev) if dev else 0)
        if initial and dev and self.run:
            self._start_device(dev)

    @Slot()
    def reloadAudio(self):
        self._load_devices()

    @Slot(int)
    def pickAudio(self, idx: int):
        if not (0 <= idx < len(self.devices)):
            return
        dev = self.devices[idx]
        self.live("d_device_index", idx)
        cap = self.engine.capture
        if cap and cap.device and cap.device.name == dev.name:
            return
        self._start_device(dev)

    def _start_device(self, dev):
        try:
            self.engine.start_audio(dev)
            self.settings["device"] = "" if dev.is_default else dev.name
            kind = "what this PC plays" if dev.kind == "loopback" else "microphone / line-in"
            self.live("d_audio", f"Capturing {kind} · {dev.rate // 1000} kHz · {dev.channels} channels")
        except Exception as e:
            self.live("d_audio", f"Could not open device: {e}")

    # ---- WLED
    @Slot(str)
    def connectWled(self, hosts: str):
        hosts = hosts.strip()
        self.put("hosts", hosts)
        self.live("d_wled", "Connecting…")
        self._wled_seen = set()
        self.engine.set_hosts(hosts)
        self._update_strip_cards()

    def _update_strip_cards(self):
        rows = []
        for t in self.engine.targets[:4]:
            rows.append({"host": t.host,
                         "title": f"{t.name if t.online else 'WLED'} · {t.host}",
                         "content": f"{t.n} LEDs · where this strip hangs" if t.n else "where this strip hangs",
                         "pos": POS_KEYS.index(t.position) if t.position in POS_KEYS else 0,
                         "edge": EDGE_KEYS.index(t.edge) if t.edge in EDGE_KEYS else 0,
                         "mirror": bool(t.mirror)})
        self.live("d_strips", rows)

    @Slot(str, int)
    def setStripPosition(self, host: str, idx: int):
        if not host or not 0 <= idx < len(POS_KEYS):
            return
        key = POS_KEYS[idx]
        self.settings.setdefault("positions", {})[host] = key
        for t in self.engine.targets:
            if t.host == host:
                t.position = key
        self._update_strip_cards()

    @Slot(str, int)
    def setStripEdge(self, host: str, idx: int):
        if not host or not 0 <= idx < len(EDGE_KEYS):
            return
        key = EDGE_KEYS[idx]
        self.settings.setdefault("edges", {})[host] = key
        for t in self.engine.targets:
            if t.host == host:
                t.edge = key
        self._update_strip_cards()

    @Slot(str, bool)
    def setStripMirror(self, host: str, on: bool):
        if not host:
            return
        self.settings.setdefault("mirrors", {})[host] = bool(on)
        for t in self.engine.targets:
            if t.host == host:
                t.mirror = bool(on)
        self._update_strip_cards()

    @Slot()
    def findWleds(self):
        self._find_wleds(auto=False)

    def _find_wleds(self, auto: bool):
        """Scan the LAN for WLEDs; new ones are added (the first new one as the top strip)."""
        from .output import discover
        if not auto:
            self.live("d_finding", True)

        def run():
            self._discovered = discover()
        self._discovered = None
        self._discover_auto = auto
        threading.Thread(target=run, daemon=True).start()

    def _apply_discovery(self):
        found, self._discovered = self._discovered, None
        self.live("d_finding", False)
        hosts = [h.strip() for h in self.settings.get("hosts", "").split(",") if h.strip()]
        new = [d for d in found if d["host"] not in hosts]
        pos = self.settings.setdefault("positions", {})
        if hosts and hosts[0] not in pos:
            pos[hosts[0]] = "bottom"
        for k, d in enumerate(new):
            hosts.append(d["host"])
            pos[d["host"]] = "top" if (k == 0 and "top" not in pos.values()) else "mirror"
        if new:
            self.connectWled(",".join(hosts))
            names = ", ".join(f"{d['host']} ({d['leds']} LEDs)" for d in new)
            self.toast.emit("success", "New WLED found",
                            f"Added {names}" + (" above the bottom strip" if len(new) == 1 else ""), 4000)
        elif not self._discover_auto:
            self.toast.emit("info", "Find WLEDs", f"{len(found)} WLED{'s' if len(found) != 1 else ''} on the "
                            "network, all already added", 3000)
        self.settings["strips_checked"] = True

    # ---- Home Assistant
    @Slot(str, str)
    def haConnect(self, url: str, token: str):
        self.put("ha_url", url.strip())
        self.put("ha_token", token.strip())
        self.save()
        self.engine.homelights.refresh_lights()     # (re)connect and read its lights
        if self.settings["ha_token"] and self.settings.get("ha_entities") is None and not self._ha_asked:
            self._ha_asked = True          # the first time: choose the lights as soon as we're in
            self._ha_pick_wait = -1

    @Slot(str)
    def haTokenPage(self, url: str):
        from .homeassistant import http_url
        QDesktopServices.openUrl(QUrl(http_url(url) + "/profile/security"))

    @Slot()
    def haChoose(self):
        hl = self.engine.homelights
        if not self.settings.get("ha_token"):
            self.toast.emit("warning", "Home Assistant", "Enter its address and an access token, then Connect", 3000)
            return
        self._ha_pick_wait = hl.lights_seq       # open once a fresh list of lights is in
        hl.refresh_lights()

    def _ha_poll(self):
        hl = self.engine.homelights
        self.live("d_ha", hl.status.replace("Home Assistant: ", "").capitalize())
        if self._ha_pick_wait is None or hl.lights is None or hl.lights_seq <= self._ha_pick_wait:
            return
        self._ha_pick_wait = None
        from .homeassistant import default_pick
        chosen = self.settings.get("ha_entities")
        picked = set(default_pick(hl.lights) if chosen is None else chosen)
        rows = []
        for x in hl.lights:
            notes = [n for n, on in (("RAVE drives it over WLED already", x["wled"]),
                                     ("group: its lights would get everything twice", x["group"]),
                                     ("brightness only", not x["color"]),
                                     ("unavailable", x["state"] == "unavailable")) if on]
            rows.append({"eid": x["entity_id"], "room": x["area"] or "No room",
                         "text": x["name"] + (f"  ·  {', '.join(notes)}" if notes else ""),
                         "checked": x["entity_id"] in picked})
        self.pickLights.emit(rows)

    @Slot("QVariantList")
    def haPicked(self, ids):
        self.settings["ha_entities"] = [str(i) for i in ids]
        self.save()

    # ---- settings page
    @Slot()
    def downloadModel(self):
        kind = self.settings.get("genre_model", "effnet")
        self.live("st_dl_enabled", False)
        self.live("st_dl_bar", True)
        self.live("st_dl_value", 0)
        self.engine.genre.classifier.download(kind)

    def _auto_check(self):
        if self.settings["check_updates"] and not self._release:
            self.checkUpdates()

    @Slot()
    def checkUpdates(self):
        if self._shut or not self.run or not self.K["packaged"] or self._update_busy:
            return
        self._update_busy = True
        self.live("update_busy", True)
        self.live("update_status", "Checking GitHub for updates…")

        def worker():
            try:
                release = updates.check()
            except Exception:
                self._checked.emit(None, "Couldn’t check GitHub for updates. Please retry later.")
            else:
                self._checked.emit(release, "")
        threading.Thread(target=worker, daemon=True).start()

    @Slot(object, str)
    def _on_checked(self, release, error):
        self._release = release
        self._update_busy = False
        self.live("update_busy", False)
        self.live("update_version", release.version if release else "")
        if release:
            self.live("update_mb", round(release.size / 1e6))
            self.live("update_status", f"RAVE {release.version} is available ({release.size / 1e6:.0f} MB).")
        else:
            self.live("update_status", error or "RAVE is up to date.")

    @Slot()
    def installUpdate(self):
        release = self._release
        if self._shut or not release or self._update_busy:
            return
        self._update_busy = True
        self.live("update_busy", True)
        self._on_progress(0)

        def worker():
            try:
                path = updates.fetch(release, lambda f: self._progress.emit(int(100 * f)))
            except Exception:
                self._fetched.emit(None, "Update download or verification failed. Please retry.")
            else:
                self._fetched.emit(path, "")
        threading.Thread(target=worker, daemon=True).start()

    @Slot(int)
    def _on_progress(self, percent):
        self.live("update_status", f"Downloading RAVE {self._release.version}… {percent}%")

    @Slot(object, str)
    def _on_fetched(self, path, error):
        if self._shut:
            return
        if path:
            try:
                updates.launch(path)
            except OSError:
                error = "Couldn’t start the installer. Please retry."
            else:
                self.quit_app()
                return
        self._update_busy = False
        self.live("update_busy", False)
        self.live("update_status", error)
        self.toast.emit("error", "RAVE update", error, 5000)

    @Slot(result=int)
    def learnedCount(self) -> int:
        from .learn import SongLearner
        return int(SongLearner.count())

    @Slot(result=int)
    def themeCount(self) -> int:
        return len(self.engine.director.store)

    @Slot()
    def forgetLearned(self):
        from .learn import SongLearner
        from . import fullsong
        fullsong.stop_all()
        self.library.clear()
        if SongLearner.forget_all():
            self.toast.emit("error", "Song library", "Some files could not be removed. Close them and retry.", 5000)
        else:
            self.toast.emit("success", "Done", "All learned songs forgotten", 2500)

    @Slot()
    def forgetThemes(self):
        st = self.engine.director.store
        for k in list(st.data):
            st.forget(k)
        self.toast.emit("success", "Done", "All song themes forgotten", 2500)

    @Slot(bool)
    def setAutostart(self, on: bool):
        from . import winstart
        if not winstart.set_enabled(bool(on)):
            self.toast.emit("error", "Start with Windows", "Couldn't change the Windows startup entry", 3000)
        self.live("st_autostart", bool(winstart.is_enabled()))

    # --------------------------------------------------------------------- window, tray, quit
    @Slot(result=bool)
    def closing(self) -> bool:
        """The window's close button. False: RAVE keeps running in the tray."""
        tray = self.tray
        if (not self._quitting and tray is not None and tray.isVisible()
                and self.settings.get("close_to_tray", True)):
            if self.window is not None:
                self.window.hide()
            self.save()
            if not self.settings.get("_tray_hint_shown"):
                self.settings["_tray_hint_shown"] = True
                tray.showMessage("RAVE keeps running", "The lights stay on. Open RAVE or quit it from this icon.",
                                 app_icon(), 4000)
            return False
        self.shutdown()
        QApplication.instance().quit()
        return True

    def shutdown(self):
        """Stop everything once (window quit, tray Quit, or Windows signing out)."""
        if self._shut:
            return
        self._shut = True
        self.timer.stop()
        self.vis.shutdown()
        self.save()
        if self.run:
            self.engine.stop()
        if self.tray is not None:
            self.tray.hide()

    def build_tray(self):
        if not QSystemTrayIcon.isSystemTrayAvailable():
            self.tray = None
            return
        self.tray = QSystemTrayIcon(app_icon(), self)
        menu = QMenu()
        act_open = QAction("Open RAVE", menu)
        act_open.triggered.connect(self.show_from_tray)
        menu.addAction(act_open)
        menu.addSeparator()
        self.tray_modes = {}
        grp = QActionGroup(menu)
        for key, text in POWER:
            a = QAction(text, menu, checkable=True)
            a.triggered.connect(lambda _=False, k=key: self.setPower(k))
            grp.addAction(a)
            menu.addAction(a)
            self.tray_modes[key] = a
        menu.addSeparator()
        act_quit = QAction("Quit RAVE", menu)
        act_quit.triggered.connect(self.quit_app)
        menu.addAction(act_quit)
        self.tray_menu = menu
        self.tray.setContextMenu(menu)
        self.tray.activated.connect(self._tray_activated)
        self.tray.show()
        self._sync_tray()

    def _tray_activated(self, reason):
        if reason in (QSystemTrayIcon.ActivationReason.Trigger, QSystemTrayIcon.ActivationReason.DoubleClick):
            w = self.window
            if w is not None and w.isVisible() and w.visibility() != w.Visibility.Minimized:
                w.hide()
            else:
                self.show_from_tray()

    def show_from_tray(self):
        w = self.window
        if w is None:
            return
        if w.visibility() == w.Visibility.Minimized or not w.isVisible():
            w.showNormal()
        w.raise_()
        w.requestActivate()

    def quit_app(self):
        self._quitting = True
        self.shutdown()
        QApplication.instance().quit()

    def _sync_tray(self):
        if self.tray is None:
            return
        key = self._power()
        if key == getattr(self, "_tray_key", None):
            return
        self._tray_key = key
        action = self.tray_modes[key]
        action.setChecked(True)
        self.tray.setToolTip(f"RAVE · {action.text()}")

    # --------------------------------------------------------------------- refresh
    def _tick(self):
        self._tick_n += 1
        n = self._tick_n
        e = self.engine
        shown = self.window is not None and self.window.isVisible()
        page = self.page if shown else ""
        with e.lock:
            frame = e.frame.copy()
            ftop = None if e.frame_top is None else e.frame_top.copy()
            f = e.features
        d = e.director
        pal = d._current_palette()
        if page == "home":                       # only paint what is visible
            # slight lift so dark palettes stay readable on the dark background
            lift = lambda fr: (np.power(fr / 255.0, 0.8) * 255).astype(np.uint8)
            for it in items.each("strip"):
                it.set_frame(lift(frame), None if ftop is None else lift(ftop))
            spec = items.each("spectrum")
            if spec:
                cols = pal(np.arange(24) / 24 * 0.7 + d.shift) * 255
                colors = [QColor(int(c[0]), int(c[1]), int(c[2])) for c in cols]
                for it in spec:
                    it.set_data(f.bands, colors, f.beat, f.kick)
            steady = not f.silent and (f.beat_lock if f.beat_lock is not None else f.beat_conf > 0.15)
            self.live("h_bar", f.bar_beat % 4 if steady else -1)      # the lit beat dot under the BPM
        showing_vis = self.vis.wants_data()
        overlay = showing_vis and self.settings["vis_song_map"]
        if not overlay:
            self.vis.state.timeline = None
        if n % 6 == 0 and (page == "home" or overlay):
            self._refresh_map(f, overlay)
        if page == "screen" and n % 2 == 0:
            st = self.settings
            for it in items.each("band"):
                it.set_data(e.screen.amb.band_img, frame / 255.0, st.get("screen_hstart", 0.0),
                            st.get("screen_hend", 1.0), st.get("screen_reverse", False))
            if n % 6 == 0:                       # the strip layout at ~10 Hz
                lay = items.each("layout")
                if lay:
                    rows = []
                    for t in e.targets:
                        a, b = e.span_of(t)
                        rows.append(dict(host=t.host, name=t.name if t.online else t.host, n=t.n, edge=e.edge_of(t),
                                         a=a, b=b, mirror=bool(t.mirror)))
                    sw, sh = e.screen.grabber.size
                    for it in lay:
                        it.set_items(rows, dict(e.strip_preview), sw / sh if sw and sh else None)
        if page == "controller" and n % 2 == 0:
            self.ctl.refresh(slow=n % 6 == 0)
        if page == "game" and n % 6 == 0:
            self.game.refresh(slow=n % 30 == 0)
        if page == "songs" and n % 90 == 0:
            self.library.poll()
        if e.game.dirty and n % 300 == 0:        # the pad game changed a setting (its timing, the difficulty)
            e.game.dirty = False
            self.save()
        if e.midi.changed:                       # a knob on the controller changed a setting
            e.midi.changed.clear()
            self._sync_settings()
        if n % 6 == 0 and (shown or n % 30 == 0):    # text at ~10 Hz keeps the layout calm (in the tray: 2 Hz)
            self._refresh_text(f, pal)

    def _refresh_map(self, f, overlay=False):
        e = self.engine
        d = e.director
        lr = e.learner
        song = lr.song
        maps = items.each("songmap")
        music = self.settings.get("source", "music") in ("music", "both")
        if not music or song is None:
            self._timeline = self.vis.state.timeline = None
            if not maps:
                return
        if not music:
            for m in maps:
                m.set_placeholder("Song map", "Switch to Music or Screen + music to see the light map of the song that's playing")
            self.live("h_map", "")
            return
        if song is None:
            rec = lr.rec
            if rec is not None:
                dur = rec.duration if rec.duration and rec.duration > rec.pos0 + 1 else 0.0
                done = rec.song_time()
                ph = (f"Learning this song…  {fmt_time(done)}" + (f" / {fmt_time(dur)}" if dur else ""),
                      "This song is being learned — its light map appears from the next play",
                      (done / dur) if dur else None)
                txt = "Recording…"
            elif getattr(lr, "analyzing", 0):
                ph = ("Analysing the last song…", "Finding its beat grid, parts, drops and movements", None)
                txt = "Analysing…"
            elif f.silent:
                ph = ("No song playing", "Play a song from the start and RAVE learns its light show", None)
                txt = ""
            else:
                ph = ("This song hasn't been learned yet",
                      "Play it from the start once — its light map appears from the next play", None)
                txt = ""
            for m in maps:
                m.set_placeholder(*ph)
            self.live("h_map", txt)
            return
        t = d.theme
        try:
            specs = dict(t.group_palettes) if t is not None else {}
        except RuntimeError:                    # changed by the engine thread mid-copy; next tick
            specs = self._timeline.specs if self._timeline and self._timeline.song is song else {}
        fallback = (t.palette if t is not None else "") or d.pal_name
        prev = self._timeline
        if prev is None or prev.song is not song or prev.specs != specs or prev.fallback != fallback:
            self._timeline = items.SongTimeline(song, specs, fallback)
        sy = lr.sync
        pos = sy.time(time.perf_counter()) if (sy is not None and sy.locked) else None
        if overlay:
            self.vis.state.timeline = self._timeline
            self.vis.state.map_pos = pos
        if not maps:
            return
        for m in maps:
            m.set_song(self._timeline)
            m.set_pos(pos)
        info = f"{len(song.sections)} parts · {len(song.movements)} movements"
        if len(song.drops):
            info += f" · {len(song.drops)} drop{'s' if len(song.drops) != 1 else ''}"
        where = f"{fmt_time(pos)} / {fmt_time(song.end)}" if pos is not None else "finding the position…"
        self.live("h_map", f"{info} · {where}")

    def _refresh_accent(self, pal):
        """The UI's accent follows the show: the clearest colour of the current palette."""
        lut = pal.lut
        if self._accent_lut is not None and np.array_equal(lut, self._accent_lut):
            return
        self._accent_lut = lut.copy()
        c = style.accent_from_lut(lut)
        style.set_accent(c)
        self.live("accent", c.name())

    def _refresh_text(self, f, pal):
        e = self.engine
        self._refresh_accent(pal)
        d = e.director
        L = self.live
        self._sync_settings()
        self._sync_power()
        g = e.genre.tracker.result
        shown = d.genre if d.mode != "effect" else g.genre
        src = self.settings.get("source", "music")
        music_on = src not in ("screen", "midi")
        badge = ("none", None)
        if f.silent:
            name = "Waiting for music…"
        else:
            name, ic = GENRE_NAMES.get(shown, shown), shown
            if d.mode == "genre":
                name += "  (locked)"
            elif shown == "none" and g.updated == 0:
                name, ic = "Listening…", "listening"
            elif shown == "none":
                name, ic = "Speech / no music", "speech"
            badge = (ic, pal.lut)
        np_txt = e.learner.recognized_title or e.nowplaying.text
        how = {"ai": "AI", "learned": "learned", "online": "online"}.get(g.source, "heuristic")
        if e.genre.tracker.online and g.source != "online":
            how = f"online + {how}"
        sub = np_txt + (f"   ·   {how} {g.confidence:.0%}" if g.updated else "")
        L("h_scene", (d.scene_title() or "") if music_on else "")
        learn_txt, learn_state = e.learner.pill_status(time.perf_counter()) if music_on else ("", "info")
        L("h_learn", learn_txt or "")
        L("h_learn_state", learn_state or "info")
        L("h_sub", sub.strip(" ·"))
        L("h_bpm", "— BPM" if (f.silent or f.beat_conf < 0.1) else f"{f.bpm:.0f} BPM")
        conf = "steady beat" if f.beat_locked else ("loose beat" if f.beat_conf > 0.15 else "no clear beat")
        sec_txt = SECTION_TXT.get(f.section, f.section)
        part = ROLE_NAMES.get(d.role, sec_txt) if d.mode != "effect" else sec_txt
        if f.silent:
            part = "Silence"
        L("h_sec", f"{part}  ·  {conf}")
        L("h_levels", f"bass {f.bass:3.0%} · mid {f.mid:3.0%} · high {f.treble:3.0%} · volume {f.volume:3.0%}")

        if src == "midi":
            badge = ("music", pal.lut)
            name = "MIDI controller"
            L("h_fx", "Played by hand")
            L("h_fx_desc", "The stage is dark until you play: pads, keys, wheels and knobs (Play › Controller)")
        elif src != "music":
            badge = ("screen" if src == "screen" else "ambient", pal.lut)
            name = "Ambient light" if src == "screen" else "Ambient light + music"
            L("h_fx", "Screen capture" if src == "screen" else "Screen colours x music")
            L("h_fx_desc", e.screen.status)
        else:
            L("h_fx", d.cur_name)
            L("h_fx_desc", EFFECTS[d.cur_name].description)
        L("h_name", name)
        for it in items.each("badge"):
            it.set_state(*badge)
        for it in items.each("palette"):
            it.set_lut(pal.lut)
        L("s_status", e.screen.status)
        pn = d.pal_name
        if pn.startswith("blend:"):                     # colour-journey step
            _, pa, pb, pt = pn.split(":")
            pn = f"{palette_label(pa)} → {palette_label(pb)} ({float(pt):.0%} of the way)"
        L("h_pal", f"Palette: {palette_label(pn)}" + ("  (locked)" if d.lock_palette else "")
          + (f"   ·   {d.reason}" if d.reason else ""))
        L("h_intensity", round(float(f.intensity), 3))
        t = d.theme
        if t and d.mode != "effect":
            age = time.time() - d.song_start
            if t.stored:
                state = f"Remembered theme · played {t.plays}×" + (" · tuned by you" if t.edited else "")
            elif t.edited:
                state = "Your theme for this song (saved)"
            elif t.confirmed or age >= 25:
                state = "Theme locked for this song" + (" (saved)" if t.key else "")
            else:
                state = f"Designing this song's theme… locks in {max(0, 25 - age):.0f} s"
            r = t.roles
            line1 = f"intro {r['intro'][0]}  ·  verse {' / '.join(r['verse'])}  ·  chorus {' / '.join(r['chorus'])}"
            line2 = f"breakdown {r['breakdown'][0]}  ·  build {r['build'][0]}  ·  drop {' / '.join(r['drop'])}"
            L("h_theme", f"{state}\n{line1}\n{line2}")
        else:
            L("h_theme", "")

        rows = [kv for kv in sorted(g.scores.items(), key=lambda kv: -kv[1])[:5] if kv[1] > 0.005] if g.scores else []
        L("h_scores", [{"name": GENRE_NAMES.get(k, ""), "pct": f"{v:.0%}", "v": round(float(v), 3)} for k, v in rows])
        if g.updated:
            en = "energetic" if g.energy > 0.25 else ("calm" if g.energy < -0.25 else "medium energy")
            va = "bright" if g.valence > 0.25 else ("dark" if g.valence < -0.25 else "neutral")
            from .genre import mood_words
            mw = mood_words(e.genre.tracker.last_moods)
            mood = (f"Mood: {en}, {va}" + (f"  ({mw})" if mw else "")) if g.genre != "none" \
                else "Speech / no clear music: calm mode"
            L("h_mood", mood + (f"  ·  music {g.music_p:.0%}" if g.source == "ai" else ""))
            tags = [tg for tg, p in g.top_labels if p > 0.08 and tg != "Music"][:4]
            heard = ("Heard: " + ", ".join(tags)) if tags else ""
            oi = e.genre.tracker.online_info
            online = f"{oi['source']}: " + ", ".join(oi["tags"][:5]) if oi else ""
            L("h_tags", "\n".join(x for x in (online, heard) if x))

        # devices / status
        tg = e.targets
        if tg:
            parts = []
            for t_ in tg:
                if t_.online:
                    parts.append(f"{DOT_ON}{t_.name} · {t_.n} LEDs · {t_.host}")
                    if t_.host not in self._wled_seen:
                        self._wled_seen.add(t_.host)
                        self.toast.emit("success", "WLED connected", f"{t_.name} · {t_.n} LEDs", 2500)
                elif t_.error:
                    parts.append(f"{DOT_OFF}{t_.host}: offline")
                else:
                    parts.append(f"{DOT_WAIT}{t_.host}: connecting")
            L("d_wled", "&nbsp;&nbsp;&nbsp;&nbsp;".join(parts))
        if self._discovered is not None:
            self._apply_discovery()
        n = self._tick_n
        if n % 30 == 0:
            L("d_pc", e.pclights.status.replace("PC lighting: ", "").capitalize())
            if self.page == "visualizer" or self.vis.fs:
                self.vis.refresh_info()
        if n % 12 == 0:
            self._ha_poll()
        if n % 60 == 0:
            self._update_strip_cards()
        L("g_on", bool(e.game.on))
        c = e.genre.classifier
        prog = c.download_progress
        want = self.settings.get("genre_model", "effnet")
        if prog is not None or c.downloading:
            L("st_dl_bar", True)
            L("st_dl_value", int((prog or 0) * 100))
            L("st_model", f"Downloading {c.downloading or want}… {(prog or 0):.0%}")
        else:
            L("st_dl_bar", False)
            missing = not c.present(want)
            if missing:
                from .discogs import SPECS
                size = SPECS[want]["size_mb"] if want in SPECS else MODEL_SIZE_MB
                L("st_dl_text", f"Download ({size} MB)")
                L("st_dl_enabled", True)
            no_url = want == "clap"                      # CLAP has no download address yet
            L("st_dl_show", missing and not no_url)
            ms = f"  ·  {e.genre.last_ms:.0f} ms per check" if (c.available and e.genre.last_ms) else ""
            note = "  ·  selected model not downloaded yet" if missing else ""
            if missing and no_url:
                note = "  ·  CLAP files are missing: make them with tools/export_clap.py"
            L("st_model", (c.status if c.available else c.status + ". Using tempo/timbre heuristics") + ms + note)
        ns = len(d.store)
        L("st_themes", f"{ns} song{'s' if ns != 1 else ''} with {'their' if ns != 1 else 'its'} own light show")
        if n % 60 == 0 or not self._l_cache.get("st_learned"):
            from .learn import SongLearner
            nl = SongLearner.count()
            L("st_learned", f"{nl} song{'s' if nl != 1 else ''} learned  ·  automatic lag compensation: lights fire "
                            f"{e.auto_lead * 1000:.0f} ms ahead (analysis 30 ms + light path - audio 30 ms)")
        sending = "streaming" if e.sending else ("handed back to WLED" if self.settings["streaming"] else "paused")
        L("h_foot", f"{e.fps:.0f} fps  ·  {sending}  ·  {e.status}")
        L("st_about", f"RAVE Ain't a Visualizer, Exactly  ·  version {__version__}  ·  {e.fps:.0f} fps  ·  "
                      f"{len(EFFECTS)} effects  ·  {len(PALETTES)} palettes")


# what the pages show before the first refresh
LIVE_DEFAULTS = {
    "update_version": "", "update_mb": 0, "update_busy": False, "update_status": "Check GitHub for a newer version of RAVE.",
    "power": "screen",
    "h_music": False, "h_name": "Waiting for music…", "h_sub": "", "h_scene": "", "h_learn": "",
    "h_learn_state": "info", "h_bpm": "— BPM", "h_sec": "", "h_levels": "", "h_fx": "", "h_fx_desc": "",
    "h_pal": "", "h_theme": "", "h_intensity": 0.0, "h_foot": "", "h_scores": [], "h_mood": "", "h_tags": "",
    "h_map": "", "h_bar": -1, "accent": style.STAGE_ACCENT,
    "s_status": "Off", "s_monitors": [], "s_monitor_index": 0,
    "d_devices": [], "d_device_index": 0, "d_audio": "What the lights listen to", "d_wled": "Connecting…",
    "d_strips": [], "d_finding": False, "d_pc": "Graphics card, motherboard, fans and RAM via OpenRGB",
    "d_ha": "Not set up",
    "st_model": "Checking…", "st_dl_show": False, "st_dl_text": "Download", "st_dl_enabled": True,
    "st_dl_bar": False, "st_dl_value": 0, "st_themes": "…", "st_learned": "", "st_about": "", "st_autostart": False,
    "v_info": "Starting the GPU renderer…", "v_failed": False, "v_fail_text": "", "v_fs": False,
    "v_displays": [], "v_display_index": 0,
    "c_status": "", "c_hint": "", "c_bank": 0, "c_sel_title": "", "c_sel_text": "", "c_jobs": [],
    "c_job_index": 0, "c_learnable": True, "c_setup_text": "Set up controller", "c_learn_text": "Learn",
    "c_rec_text": "", "c_rec_btn": "Record", "c_clear_enabled": False, "c_play": True, "c_ref": "",
    "g_on": False, "g_status": "", "g_mode": "pads", "g_diff": "normal", "g_part": "auto", "g_part_text": "",
    "g_calib": False, "g_surge_note": "", "g_duck_note": "", "g_loop_text": "", "g_looping": False,
    "g_songs_note": "", "g_songs": [], "g_patch_index": 0, "g_patch_name": "", "g_patch_usable": False,
    "g_patch_own": False,
}
