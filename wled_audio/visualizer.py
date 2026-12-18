"""Music visualizer rendered with Qt's QRhi on Direct3D 11.

The strip colours, song palette, waveform and spectrum feed abstract fields.
Light wall keeps the physical layout of the LEDs. The pad game overlays any look.

* VisState    – the engine's frames with their song palette, taken in order at each
                displayed frame (main thread), shared by all windows.
* VisWindow   – a native QWindow with its own D3D11 swapchain. HDR displays get an scRGB
                (FP16) swapchain so lamps and flashes shine above SDR white; SDR displays get
                tone-mapped, dithered 8-bit. It renders at the display's refresh rate (vsync)
                and only while it is exposed.
* The page around it (looks, display picker, HDR switch, fullscreen) is qml/VisualizerPage.qml,
  driven by vis_controller.VisController.

* Pipeline    – the GPU passes, shared by the windows and tools/render_vis.py.

Per frame: a light buffer at display resolution up to 4K (with feedback for haze, trails and
the liquid warp, or a particle simulation for Swarm), a full-resolution composite (linear
HDR light), a five-level bloom chain of that picture, and a final pass that adds the glow,
moves the camera with the song (push-in on a build-up, shock ring on a drop), draws the
song title and tone-maps. A native window is used instead of QOpenGLWidget because GL
widgets make the whole Mica window black, and the widget backing store can't show HDR anyway.

The visualizer knows the song like the lights do: the part (verse, chorus, build-up, drop),
how big this chorus is (the arc), snares, hi-hats, downbeats, the stereo balance, the
palette's key / fill / accent colours, the waveform, pitch classes, spectral brightness
and upcoming mapped drum hits all reach the shaders.
"""
from __future__ import annotations

import ctypes
import math
import os
import time
import traceback
from collections import deque
from ctypes import wintypes

import numpy as np
from PySide6.QtCore import QEvent, QPoint, QSize, Qt, QTimer, Signal
from PySide6.QtGui import (QColor, QCursor, QFont, QFontMetrics, QGuiApplication, QImage, QPainter, QRhi, QRhiBuffer, QRhiColorAttachment,
                           QRhiD3D11InitParams, QRhiDepthStencilClearValue, QRhiGraphicsPipeline, QRhiSampler,
                           QRhiShaderResourceBinding, QRhiShaderStage,
                           QRhiSwapChain, QRhiTexture, QRhiTextureRenderTargetDescription,
                           QRhiTextureSubresourceUploadDescription, QRhiTextureUploadDescription,
                           QRhiTextureUploadEntry, QRhiVertexInputLayout, QRhiViewport, QShader, QSurface, QWindow)

from .game_view import GAME_SIZE, GameView
from .hdr10plus import GamingOutput
from .items import SongTimeline
from .visual_score import VisualScore

SHADER_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "shaders")
# a frame that fails is written here (the app has no console), and the picture carries on
ERROR_LOG = os.path.join(os.environ.get("APPDATA", os.path.expanduser("~")), "WLEDAudio", "visualizer.log")
# Preserve settings, shortcuts and shader indices across the move to abstract looks.
LOOKS = (("stage", "Mirage"), ("wall", "Light wall"), ("tunnel", "Undertow"), ("liquid", "Marble"),
         ("curtain", "Glitch"), ("floor", "Moiré"), ("eq", "Spectral"), ("hive", "Culture"),
         ("scope", "Phase"), ("burst", "Scatter"), ("arena", "Recursion"), ("prism", "Kaleido"),
         ("afterimage", "Afterimage"), ("nebula", "Swarm"), ("ferrofluid", "Mercury"),
         ("horizon", "Horizon"), ("bass", "Bassline"))
LOOK_KEYS = [k for k, _ in LOOKS]
NEBULA = LOOK_KEYS.index("nebula")
LOOK_SHORTCUTS = {Qt.Key.Key_Minus: "arena", Qt.Key.Key_Equal: "prism", Qt.Key.Key_I: "afterimage",
                  Qt.Key.Key_N: "nebula", Qt.Key.Key_R: "ferrofluid", Qt.Key.Key_H: "horizon", Qt.Key.Key_B: "bass"}
# Camera travel during a build, kick travel, drop refraction, glow gain.
# Most of the movement now comes from the field itself, especially on the snare.
LENSES = {
    "stage": (.016, .0, .0, 1.04), "wall": (.018, .003, .0, .83),
    "tunnel": (.064, .009, .35, .86), "liquid": (.012, .0, .0, .66),
    "curtain": (.0, .0, .0, .56), "floor": (.012, .0, .0, .52),
    "eq": (.0, .0, .0, .76), "hive": (.009, .0, .0, .72),
    "scope": (.0, .0, .0, .78), "burst": (.026, .004, .19, 1.06),
    "arena": (.036, .0, .0, .69), "prism": (.054, .009, .21, .94),
    "afterimage": (.0, .0, .0, .62), "nebula": (.042, .0, .0, 1.18),
    "ferrofluid": (.032, .0, .0, .60), "horizon": (.035, .006, .0, .93),
    "bass": (.0, .0, .0, .74),
}
# what the light wall plays: the strip's own history (the original), or a pattern of its own
WALLS = (("history", "Strip history"), ("blocks", "Blocks"), ("rings", "Rings"), ("chevron", "Chevrons"),
         ("spectrum", "Spectrum"), ("checker", "Checker"), ("scanner", "Scanner"), ("rain", "Rain"),
         ("mirrorball", "Mirror ball"), ("plasma", "Plasma"), ("diamonds", "Diamonds"), ("chase", "Chase"),
         ("pinwheel", "Pinwheel"), ("ribbons", "Ribbons"), ("pops", "Pops"), ("shutters", "Shutters"),
         ("warp", "Warp"))
WALL_KEYS = [k for k, _ in WALLS]
CALM_LOOKS = ["stage", "liquid", "eq", "scope", "nebula", "afterimage", "horizon"]
LIGHT_BUDGETS = (3840 * 2160, 1920 * 1080, 1280 * 720)  # pixels in each of four history textures
UBUF_SIZE = (49 + 24 + 8 + 1 + 3 + 30 + 7) * 16   # see shaders/base.glsl
_RELEASE = np.array([.145, .105, .078, .060], np.float32)
BLOOM_LEVELS = 5
TITLE_SIZE = (1024, 160)
BAND_KEYS = {Qt.Key.Key_1: 0, Qt.Key.Key_2: 1, Qt.Key.Key_3: 2, Qt.Key.Key_4: 3}
GAME_KEYS = {Qt.Key.Key_D: 0, Qt.Key.Key_F: 1, Qt.Key.Key_J: 2, Qt.Key.Key_K: 3}     # the pad game without a controller
# how big each part of the song is for the picture (the lights use the same idea)
PART_LEVEL = {"": 0.55, "idle": 0.1, "intro": 0.3, "verse": 0.5, "breakdown": 0.25, "build": 0.6,
              "chorus": 0.85, "drop": 1.0}
PEAKS = ("chorus", "drop")


# =============================================================================== displays
class _MONITORINFOEX(ctypes.Structure):
    _fields_ = [("cbSize", wintypes.DWORD), ("rcMonitor", wintypes.RECT), ("rcWork", wintypes.RECT),
                ("dwFlags", wintypes.DWORD), ("szDevice", wintypes.WCHAR * 32)]


_outputs_cache: tuple[float, list[dict]] = (0.0, [])


def dxgi_outputs(max_age: float = 5.0) -> list[dict]:
    """[{name, left, top, width, height, hdr, peak}] for every display (cached a few seconds)."""
    global _outputs_cache
    now = time.monotonic()
    if now - _outputs_cache[0] < max_age:
        return _outputs_cache[1]
    out = []
    try:
        from .screen import AVAILABLE, COLORSPACE_HDR10, DXGI_OUTPUT_DESC1
        if AVAILABLE:
            from dxcam.core.device import Device
            from dxcam.util.io import enum_dxgi_adapters
            from .screen import IDXGIOutput6
            for adapter in enum_dxgi_adapters():
                for o in Device(adapter).enum_outputs():
                    d = DXGI_OUTPUT_DESC1()
                    try:
                        o.QueryInterface(IDXGIOutput6).GetDesc1(ctypes.byref(d))
                    except Exception:
                        continue
                    r = d.DesktopCoordinates
                    out.append(dict(name=d.DeviceName, left=r.left, top=r.top, width=r.right - r.left,
                                    height=r.bottom - r.top, hdr=d.ColorSpace == COLORSPACE_HDR10,
                                    peak=float(d.MaxLuminance or 0.0)))
    except Exception:
        pass
    _outputs_cache = (now, out)
    return out


def output_for_screen(screen) -> dict | None:
    """Match a QScreen to its DXGI output (Qt keeps the physical top-left in screen geometry)."""
    if screen is None:
        return None
    g = screen.geometry()
    outs = dxgi_outputs()
    for o in outs:
        if o["left"] == g.x() and o["top"] == g.y():
            return o
    dpr = screen.devicePixelRatio()
    for o in outs:
        if abs(o["width"] - g.width() * dpr) < 2 and abs(o["height"] - g.height() * dpr) < 2:
            return o
    return None


def output_for_window(hwnd: int) -> dict | None:
    try:
        u = ctypes.windll.user32
        u.MonitorFromWindow.restype = wintypes.HMONITOR
        hmon = u.MonitorFromWindow(wintypes.HWND(hwnd), 2)
        mi = _MONITORINFOEX()
        mi.cbSize = ctypes.sizeof(_MONITORINFOEX)
        if not u.GetMonitorInfoW(wintypes.HMONITOR(hmon), ctypes.byref(mi)):
            return None
        for o in dxgi_outputs():
            if o["name"] == mi.szDevice:
                return o
    except Exception:
        pass
    return None


def sdr_white(name: str) -> float:
    try:
        from .screen import sdr_white_nits
        return sdr_white_nits(name) or 200.0
    except Exception:
        return 200.0


def screen_label(screen) -> str:
    o = output_for_screen(screen)
    g = screen.geometry()
    dpr = screen.devicePixelRatio()
    w, h = (o["width"], o["height"]) if o else (round(g.width() * dpr), round(g.height() * dpr))
    name = screen.model() or screen.name()
    hz = screen.refreshRate()
    return f"{name}  ·  {w}×{h}  ·  {hz:.0f} Hz" + ("  ·  HDR" if o and o["hdr"] else "")


def screen_key(screen) -> str:
    g = screen.geometry()
    return f"{screen.model() or screen.name()}@{g.x()},{g.y()}"


# =============================================================================== shared state
class _Flight:
    """Aim a trail at a mapped hit. Only the actual hit can fire a burst."""

    def __init__(self):
        self.start = self.target = -1e9
        self.seed = 0.

    def update(self, now, ahead, duration, hit, rng):
        # A fill needn't be on the grid. Only use the launch position for
        # the matching hit. The forecast on that frame is for the next one.
        arrived = hit and abs(now - self.target) <= .075
        seed = None
        if hit:
            seed = self.seed if arrived else float(rng.random() * 50.)
        if arrived or now > self.target + .075:
            self.target = -1e9
        if ahead > 0 and abs(now + ahead - self.target) <= .075:
            # Follow small corrections without restarting the flight.
            self.target = now + ahead
        elif .12 <= ahead <= duration:
            self.start, self.target = now, now + ahead
            self.seed = float(rng.random() * 50.)
        return seed

    def progress(self, now):
        if self.start <= now <= self.target and self.target > self.start:
            return (now - self.start) / (self.target - self.start)
        return -1.


class _Camera:
    """Signed distance along a look's path, shared by every display.

    Tempo sets the pace of the camera. The density of actual attacks lets
    a double-time fill accelerate it even on a fixed or missing beat grid.
    """
    def __init__(self):
        self.distance = self.speed = self.drive = self.dolly = 0.
        self.backing_distance = self.backing_speed = 0.
        self.rest_distance = self.rest_speed = 0.
        self._tempo = 120.
        self._density = self._baseline = 0.
        self._gain = 1.
        self.flow = self._note_hold = 0.
        self._intro_released = False
        self.pace = 1.
        self._level = None
        self._bass = 0.
        self._punch = .13

    def _motion_pace(self, f, dt, calm, active, release):
        """Ease sustained travel without slowing the beat clock or delaying hits."""
        if not active or f.silent or f.level_db < -62.:
            self._level = None
            self._punch = .13
            if not active:
                self.pace = 1.
            return
        # A sustained bass note can fill the normalized meters and generate
        # many kick flags. Measure how far each attack stands out from the
        # preceding sound. A change of playback gain cancels in the dB gap.
        if self._level is None:
            self._level, self._bass = f.level_db, f.bass
        edge = max((f.level_db - self._level - 2.) / 4., (f.bass - self._bass - .08) / .25)
        follow = 1. - math.exp(-dt / .18)
        self._level += (f.level_db - self._level) * follow
        self._bass += (f.bass - self._bass) * follow
        self._punch += (min(1., max(0., edge)) - self._punch) * (1. - math.exp(-dt / 1.3))

        # A gentle performance may have a quick subdivision as its grid.
        # Conversely, a slow, punchy groove should keep its momentum.
        slow = min(1., max(0., (126. - self._tempo) / 22.))
        soft = min(1., max(0., (.13 - self._punch) / .075))
        ease = .40 * max(.55, soft) if calm else .56 * slow * soft
        target = 1. - ease * (1. - release)
        self.pace += (target - self.pace) * (1. - math.exp(-dt / (.25 if target > self.pace else 1.)))

    def step(self, f, dt, activity, level, bar, show, note_rise, score):
        role = show.get("role", "")
        build, impact = show.get("build", 0.), show.get("impact", 0.)
        calm = show.get("song_calm", show.get("calm", False))
        rate = min(2., max(.4, show.get("speed", 1.)))
        adaptive = show.get("music_motion", show.get("audio_driven", False))
        if not activity:
            self._motion_pace(f, dt, calm, False, 0.)
            self.speed = self.backing_speed = self.rest_speed = 0.
            self.flow = self._note_hold = 0.
            self._density *= math.exp(-dt / .43)
            self.drive *= math.exp(-dt / .28)
            self._baseline = self.drive
            return

        bpm = min(190., max(65., f.bpm)) if f.beat_locked and f.bpm > 0 else 120.
        # A six-count map can mark the subdivisions twice as often as
        # the live pulse. Pair them for travel only, even before live lock.
        if adaptive and f.mapped_grid and show.get("meter") == 6 and f.bpm > 190.:
            bpm = .5 * f.bpm
        self._tempo += (bpm - self._tempo) * (1. - math.exp(-dt / .48))
        release = min(1., max(impact, score.returning, build, float(f.drop)))
        self._motion_pace(f, dt, calm, adaptive, release)
        rate *= self.pace
        tempo = self._tempo / 120.
        # A kick, a hat and a broadband onset in one tick count as one
        # attack. A coasting beat tracker alone never builds up density.
        hit = max(float(f.kick), .86 * f.snare, .53 * f.hihat,
                  (.44 + .44 * f.onset_strength) if f.onset else 0.)
        # Count a newly sounding band even when the drum detector is
        # quiet. Ignore the next few ticks of the same strum or accent.
        self._note_hold -= dt
        if self._note_hold <= 0. and note_rise > .20:
            hit = max(hit, min(.68, (note_rise - .20) * 1.4))
        if hit:
            self._note_hold = .085
        self._density = min(1.3, self._density * math.exp(-dt / .65) + .20 * hit)
        busy = min(1., self._density)
        power = .40 * f.volume + .30 * f.bass + .30 * f.intensity
        pace = max(0., min(1., (tempo - .62) / .77))
        target = .31 * power + .37 * busy + .19 * pace + .13 * level + .20 * build
        if role in PEAKS or f.drop:
            target += .14
        self.drive += (min(1., target) - self.drive) * (1. - math.exp(-dt / .23))
        self._baseline += (self.drive - self._baseline) * (1. - math.exp(-dt / 2.2))

        # A sustained groove breathes out before the next four-bar phrase.
        # Faster passages override the pullback. A sudden loss of drums
        # also brings the camera back without needing song recognition.
        change = self.drive - self._baseline
        retreat = max(0., min(1., (-change - .045) * 7.))
        # Live section recognition may lag a return of the drums by
        # several seconds. Let a clear groove release the opening shot.
        if role != "intro":
            self._intro_released = False
        elif self.drive >= .52 or busy >= .5:
            self._intro_released = True
        if f.drop or impact > .1 or build > .16:
            retreat = 0.
        elif role == "breakdown":
            retreat = 1.
        elif role == "intro" and not self._intro_released:
            retreat = 1.
        elif f.beat_locked and role != "drop":
            # One smooth turn in the final bar only. An unbounded cosine
            # also brakes in the second bar and can cancel a whole verse.
            turn = math.sin(math.pi * max(0., bar % 4. - 3.)) ** 2
            retreat = max(retreat, turn * (1. - min(1., 5. * max(0., change))))
        # Give a lone sustained line room. Hold the lens for the last
        # moment before a mapped entrance, then follow the live attack.
        retreat *= 1. - score.returning
        forward = .21 + (.10 + 2.55 * self.drive ** 2.05) * tempo
        reverse = .44 + .93 * max(self.drive, self._baseline)
        goal = forward - (forward + reverse) * retreat
        goal += .72 * impact + .37 * f.drop + .21 * hit * (1. - retreat)
        goal *= (.42 + .58 * score.fullness) * (1. - .58 * score.anticipation ** 3)
        goal += .91 * score.returning
        # Windows playback volume can put a busy song below the threshold
        # for bright lights. Carry motion on the normalized music, fading
        # this floor near silence. Brightness and flash limits stay intact.
        signal = min(1., max(0., (f.level_db + 62.) / 10.))
        motion = max(activity, signal * min(.96, .24 + .20 * power + .82 * busy))
        self._gain = .18 + .52 * busy if calm else 1.
        strength = motion * self._gain
        self.flow = rate * motion * (.67 + .88 * self.drive) * (.55 + .3 * busy if calm else 1.)
        goal = min(2.65, goal) * strength * rate
        old = self.speed
        self.speed += (goal - old) * (1. - math.exp(-dt / (.13 if impact or f.drop else .29)))
        self.distance += .5 * (old + self.speed) * dt
        # Integrate the slower path too. Scaling a position by the
        # current backing would jump backwards as the instruments fade.
        old_backing = self.backing_speed
        self.backing_speed = self.speed * score.backing_rate
        self.backing_distance += .5 * (old_backing + self.backing_speed) * dt
        # Horizon and Glitch can brake sooner without sliding backwards
        # or jumping to catch up with the other looks on a bass return.
        old_speed = self.rest_speed
        self.rest_speed = self.backing_speed * (1. - score.rest)
        self.rest_distance += .5 * (old_speed + self.rest_speed) * dt
        # A finite excursion for close-up details that cannot tile to
        # infinity. Keep position independent of instantaneous speed.
        push = .65 * math.sin(.96 * self.distance) + .35 * math.tanh(self.speed * 1.8)
        self.dolly += (push * strength - self.dolly) * (1. - math.exp(-dt / .24))

    def sample(self, ahead, running):
        speed = self.speed if running else 0.
        drive = self.drive * self._gain if running else 0.
        return self.distance + speed * ahead, speed, drive, self.dolly


class VisState:
    """What the visualizer shows: the engine's frames (pulled at the display's refresh)
    with what the director is doing, plus the palette (set by the UI tick)."""
    W = 256                   # texels per LED row (longer strips are resampled)
    H = 256                   # rows of LED history: 60 per second, about 4 seconds
    RATE = 60.0

    def __init__(self):
        self.data = np.zeros((4, self.W, 4), np.uint8)   # rows: bottom strip, top strip, palette, waveform
        self.data[..., 3] = 255
        self.data[3, :, :3] = 128
        self.hist = np.zeros((self.H, self.W, 4), np.uint8)
        self.spectral = np.zeros((self.H, 24), np.uint8)
        self.hist[..., 3] = 128                # silent waveform contour
        self.rows = 0                         # history rows written so far
        self.version = 0
        self.n = 60
        self.has_top = False
        self.t0 = time.perf_counter()
        self._hist_t: float | None = None
        self.kick_t = self.beat_t = self.drop_t = self.onset_t = -1e9
        self.snare_t = self.hat_t = self.down_t = self.part_t = self.song_t = -1e9
        self.kick_ts, self.kick_seeds = [-1e9] * 4, [0.0] * 4      # the last four kicks / snares
        self._kick_audio_ts = [-1e9] * 4
        self.kick_bass = [0.] * 4
        self.snare_ts, self.snare_seeds = [-1e9] * 4, [0.0] * 4
        self.bpm = 120.0
        self.phase = 0.0
        self.phase_t = self.t0
        self._beats = 0                       # whole beats so far: with the phase, a beat position that never jumps back
        self._bar0 = 0                        # the beat count of a bar's first beat (mod 4)
        self._bars = 0                        # bars so far, counted on the song's own bar lines (a bar is not always four beats)
        self._bar_pos = 0.0                   # the beat position of the last bar line
        self._bar_carry = 0.0                 # progress already shown when a bar line came late
        self._bar_len = 4                     # beats in a bar
        self._down_pos = 0.0                  # the beat position of the last bar line that was heard
        self._bar_ns: list = []               # the last few bars' lengths
        # a learned song knows what comes: seconds left in this part, its length, the next part and its length
        self.part_left = self.part_len = self.next_len = -1.0
        self.next_role = ""
        self.peaks = np.zeros(24, np.float32) # the bands' peaks: up at once, down slowly
        # The wall has its own peak caps. Abstract looks need faster,
        # independent motion even in the middle of a sustained chord.
        self.voices = np.zeros((24, 4), np.float32)
        self._fall = np.zeros(24, np.float32)
        self.live = self.live_to = 0.0        # music is playing (smoothed)
        self.activity = 1.0                   # depth of motion for the current passage
        self._body_db = self._peak_db = None
        self.audio = np.zeros(4, np.float32)
        self.drift = np.zeros(4, np.float64)
        self._backing_drift = np.zeros(4, np.float64)
        self._rest_clock = 0.
        self._speed = np.zeros(4, np.float64)
        self.flex = np.zeros(4, np.float64)
        self._velocity = np.zeros(4, np.float64)
        self.camera = _Camera()
        self.performance = None
        self.position = None
        self.arrangement = np.zeros(8, np.float32)
        self.colour_score = np.zeros(8, np.float32)
        self.visual_parts = np.zeros(28, np.float32)
        self.score = VisualScore()
        self.bands = np.zeros(24, np.float32)
        self._band_ref = np.zeros_like(self.bands)
        self._accents = np.zeros(4, np.float32)
        self.chroma = np.zeros(12, np.float32)
        self.centroid = .5
        self.variation = self.opening = 0.
        self._kick_flight, self._snare_flight = _Flight(), _Flight()
        self.avg = np.zeros(4, np.float32)
        self.hit = 0.0
        self.intensity = 0.5
        self.fed = 0.0
        self.source = deque()                 # the engine's frame queue (Engine.vis_frames)
        self.game = None                      # the pad game (Engine.game), drawn over the picture while it is on
        # the song, as the director sees it
        self.role = ""
        self.level = self.level_to = 0.55     # how big this part is (smoothed for the picture)
        self.build = self.breath = self.impact = 0.0   # same cues as the strips
        self.groove = self.kick_amp = self.onset_amp = 0.0
        self.music = self.strobe = True
        self.genre = ""
        self.lift = 0.5
        self.drop_in = -1.0
        self.pan = 0.0
        self.seed = 0                         # the song's theme seed: each song gets its own variations
        self.title, self.scene = "", ""
        self.title_ver = 0
        self.timeline: SongTimeline | None = None
        self.map_pos = None
        self.calm = False
        self.song_id = self.parts = self.peak_parts = self.drops = 0     # counters the Auto look follows
        self.motion_id = 0
        self.roles = np.full((3, 3), 0.2, np.float32)               # key / fill / accent, linear
        self.flow = np.zeros(2, np.float32)   # which way the light moves on the left / right half
        self._cent = [None, None]
        self._wave_peak = 0.05
        self._trace = None
        self._tscale = 1.0
        self._rng = np.random.default_rng()

    def _reset_motion(self, f):
        """A song change or seek shouldn't replay the last four seconds of the old show."""
        self.motion_id += 1
        self.hist[..., :3] = 0
        self.hist[..., 3] = 128
        self.spectral.fill(0)
        self.rows += self.H                  # every window uploads the entire ring again
        self.peaks.fill(0)
        self.voices.fill(0)
        self._fall.fill(0)
        self._band_ref.fill(0)
        self._accents.fill(0)
        self.chroma.fill(0)
        self.drift.fill(0)
        self._backing_drift.fill(0)
        self._rest_clock = 0.
        self._speed.fill(0)
        self.flex.fill(0)
        self._velocity.fill(0)
        self.camera = _Camera()
        self.performance = None
        self.position = None
        self.arrangement = np.zeros(8, np.float32)
        self.colour_score = np.zeros(8, np.float32)
        self.visual_parts = np.zeros(28, np.float32)
        self.score = VisualScore()
        self.centroid = .5
        self.opening = 0.
        self._kick_flight, self._snare_flight = _Flight(), _Flight()
        self._body_db = self._peak_db = None
        self.flow.fill(0)
        self._cent = [None, None]
        self.kick_t = self.snare_t = self.hat_t = self.onset_t = -1e9
        self.beat_t = self.down_t = self.drop_t = -1e9
        self.kick_ts = [-1e9] * 4
        self._kick_audio_ts = [-1e9] * 4
        self.kick_bass = [0.] * 4
        self.snare_ts = [-1e9] * 4
        self._bars, self._bar_len, self._bar_ns = 0, 4, []
        self.variation = self._variation()
        self._bar_carry = 0.0
        self._bar_pos = self._down_pos = f.beat_count - f.bar_beat
        self._wave_peak = 0.05
        self._trace = None
        self.groove = 0.0

    @staticmethod
    def _fit(frame: np.ndarray, w: int) -> np.ndarray:
        n = len(frame)
        if n <= w:
            return frame
        x = np.linspace(0, n - 1, w)
        return np.stack([np.interp(x, np.arange(n), frame[:, c]) for c in range(3)], axis=1)

    def _palette(self, lut):
        self.data[2, :, :3] = np.clip(np.asarray(lut) * 255., 0, 255).astype(np.uint8)

    def set_style(self, lut, brightness: float = 1.0):
        """Set the gradient explicitly for standalone previews without an engine."""
        if lut is not None and len(lut) == 256:
            self._palette(lut)
            self.version += 1

    def pull(self):
        """Take the engine's new frames, in order (called once per displayed frame).
        Every engine frame becomes exactly one history row and keeps its own kick / beat /
        drop flags, so nothing is shown twice or dropped the way sampling the newest frame
        on a separate UI timer (62.5 Hz against the engine's 60 Hz) did."""
        q = self.source
        while q:
            try:
                item = q.popleft()
            except IndexError:
                break
            self.push(*item)

    def push(self, t: float, frame, top, f, hit: float, show: dict | None = None):
        show = show or {}
        dt = min(0.1, max(0.0, t - self.fed)) if self.fed else 1.0 / self.RATE
        self._song(t, f, show)
        if show.get("lut") is not None:
            self._palette(show["lut"])
        if not self.fed or self.song_t == t or abs(f.beat_count - self._beats) > 2:
            self._reset_motion(f)
        line = show.get("timeline")
        position = show.get("song_position")
        if line is not self.performance or position is None or self.position is None or abs(position-self.position) > .3:
            self.arrangement.fill(0.)
            self.colour_score.fill(0.)
            self.visual_parts.fill(0.)
        self.performance, self.position = line, position
        if line is not None and position is not None:
            values = np.zeros(108, np.float32)
            line.write(values, position)
            self.arrangement += (values[100:108]-self.arrangement)*(1.-math.exp(-dt*5.))
            extra = np.zeros(8, np.float32)
            line.accents(extra, position)
            parts = np.zeros(28, np.float32)
            line.visual_parts(parts, position)
            # Let the spotlight breathe across brief classification gaps, but
            # preserve the articulation of each new note inside the phrase.
            self.visual_parts[12:15] += (parts[12:15]-self.visual_parts[12:15])*(1.-math.exp(-dt*3.))
            self.visual_parts[15] = parts[15]
            blend = 1.-math.exp(-dt*5.)
            self.visual_parts[:12] += (parts[:12]-self.visual_parts[:12])*blend
            self.visual_parts[16:] += (parts[16:]-self.visual_parts[16:])*blend
            self.colour_score[:3] = extra[:3]
            self.colour_score[3:] += (extra[3:]-self.colour_score[3:])*(1.-math.exp(-dt*3.))
        self._waveform(show.get("wave"), dt)
        # Smooth once per engine frame. Two displays must show the same motion,
        # even if they refresh at different rates or drain several frames at once.
        opening = self.level_to > self.level and not self.calm
        rate = (17.0 if f.drop or self.impact else 8.0) if opening else 3.0
        self.level += (self.level_to - self.level) * (1.0 - np.exp(-dt * rate))
        locked = f.beat_locked and not f.silent and self.music
        self.groove += (float(locked) - self.groove) * (1.0 - np.exp(-dt * 6.0))
        audible = self._dynamics(f, dt, show.get("audio_driven", False))
        self.live_to = float(audible)
        # Open on the first audible frame. A slow release bridges spaces
        # between notes, but the same fade on entry swallows the first hit.
        if self.live_to and (f.kick or f.onset or f.drop):
            self.live = max(self.live, .72)
        self.live += (self.live_to - self.live) * (1.0 - np.exp(-dt * (34 if self.live_to else 3.5)))
        fr = np.clip(self._fit(frame.astype(np.float32), self.W), 0, 255).astype(np.uint8)
        n = len(fr)
        self.n = max(1, n)
        self.data[0, :n, :3] = fr
        if top is not None and len(top):
            tp = np.clip(self._fit(top.astype(np.float32), self.W), 0, 255).astype(np.uint8)
            self.data[1, :len(tp), :3] = tp
            self.has_top = True
        else:
            self.data[1, :n, :3] = fr
            self.has_top = False
        # The waveform and the strip share one clock and one texture upload.
        row = self.hist[self.rows % self.H]
        row[:, :3] = self.data[0, :, :3]
        row[:, 3] = self.data[3, :, 1]
        self.rows += 1
        self._hist_t = t
        self.version += 1
        # Chroma and brightness are already smoothed in the analyzer. Let
        # older chords die away during silence instead of freezing a shape.
        if self.music and audible:
            self.chroma[:] = f.chroma
            self.centroid = f.centroid
        else:
            self.chroma *= np.exp(-dt * 7.)
            self.centroid += (.5 - self.centroid) * (1. - np.exp(-dt * 5.))
        self.variation += (self._variation() - self.variation) * (1. - np.exp(-dt * 1.8))
        peak = self.role in PEAKS or f.drop or t - self.drop_t < .35
        self.opening += (float(peak) - self.opening) * (1. - np.exp(-dt * (14. if peak else 3.)))
        # Scatter can anticipate mapped hits only while in sync. Live
        # drums still fracture the image when the grid drops out.
        if locked and audible and f.mapped_grid and not self.calm:
            kick_in, snare_in = f.kick_in, f.snare_in
        else:
            self._kick_flight.target = self._snare_flight.target = -1e9
            kick_in = snare_in = -1.
        flight = min(.55, max(.24, f.beat_period * .88))
        kick_seed = self._kick_flight.update(t, kick_in, flight * .75, f.kick and audible, self._rng)
        snare_seed = self._snare_flight.update(t, snare_in, flight, f.snare and audible, self._rng)
        # events become timestamps, so envelopes stay smooth at any frame rate
        if f.kick and audible:
            self.kick_amp = min(1.0, max(0.35, 0.35 + 1.3 * (f.kick_strength - 0.5)))
            self.kick_t = t
            self.kick_ts = [t] + self.kick_ts[:3]
            self.kick_seeds = [kick_seed] + self.kick_seeds[:3]
            self._kick_audio_ts = [t + f.kick_lead] + self._kick_audio_ts[:3]
            self.kick_bass = [0.] + self.kick_bass[:3]
        if audible:
            # Start each wave on the show clock, but measure its low end
            # on the input clock. A forecast may precede the audio by
            # more than one hit when latency compensation is high.
            for i, at in enumerate(self._kick_audio_ts):
                if at <= t <= at + .05:
                    self.kick_bass[i] = max(self.kick_bass[i], f.bass)
        if f.snare and audible:
            self.snare_t = t
            self.snare_ts = [t] + self.snare_ts[:3]
            self.snare_seeds = [snare_seed] + self.snare_seeds[:3]
        if f.hihat and audible:
            self.hat_t = t
        if f.downbeat and locked and audible:
            self.down_t = t
        if f.onset and audible:
            self.onset_amp = float(f.onset_strength)
            self.onset_t = t
        if f.drop and self.music and audible:
            self.drop_t = t
            self.drops += 1
        if f.pulse and audible:
            self.beat_t = t
        self.bpm = float(f.bpm) if f.bpm > 0 else 120.0
        self._tscale = float(np.clip(60.0 / max(40.0, self.bpm) / 0.5, 0.6, 1.6)) if f.beat_conf >= 0.2 else 1.0
        ph = float(f.beat_phase)
        self._beats = int(f.beat_count)
        self._bar0 = (self._beats - int(f.bar_beat)) % 4
        self.phase, self.phase_t = ph, t
        pos = self._beats + ph
        if f.downbeat and locked:
            shown = self.bar_at(t)
            if pos - self._bar_pos > 1.5:
                self._bars += max(1, int((pos - self._bar_pos) / self._bar_len))
            self._bar_pos = float(round(pos))
            beats = int(round(pos - self._down_pos))
            self._down_pos = pos
            if 2 <= beats <= 12:                              # a bar is as long as most of the last few were
                self._bar_ns = (self._bar_ns + [beats])[-5:]
                meter = sorted(self._bar_ns)[len(self._bar_ns) // 2]
                # One missing marker makes the interval a whole multiple of
                # the meter. Wait for a second such interval before changing it.
                if meter % self._bar_len or self._bar_ns.count(meter) >= 2:
                    self._bar_len = meter
            # A genuinely longer bar can arrive after the expected boundary.
            # Rejoin its timing over the next bar without reversing the camera.
            self._bar_carry = max(0.0, shown - self._bars - (pos - self._bar_pos) / self._bar_len)
        elif pos - self._bar_pos >= self._bar_len + (1.5 if locked else 0.0):
            self._bars += 1
            self._bar_pos += self._bar_len
            self._bar_carry = 0.0
        elif pos < self._bar_pos - 1.0:                       # the beat count started over
            self._bar_pos = float(np.floor(pos))
            self._bar_carry = 0.0
        self.part_left, self.part_len = float(getattr(f, 'part_left', -1.0)), float(getattr(f, 'part_len', -1.0))
        self.next_role, self.next_len = str(getattr(f, 'next_role', '')), float(getattr(f, 'next_len', -1.0))
        self.audio[:] = (f.bass, f.mid, f.treble, f.volume)
        b = np.asarray(f.bands, np.float32)
        self.bands[:min(24, len(b))] = b[:24]
        note_rise = self._attacks(f, show.get("wave"), dt)
        self._move_layers(dt)
        self.score.step(f, dt, audible and self.music, self.seed, self.role,
                        show.get("song_calm", self.calm), self.build)
        self.camera.step(f, dt, self.activity if audible and self.music else 0.,
                         self.level, self.bar_at(t), show, note_rise, self.score)
        self.spectral[(self.rows - 1) % self.H] = np.clip(self.bands * (255. if audible else 0.), 0, 255)
        # Integrate motion on the audio thread's clock. A bass hit pushes
        # a current forward and leaves it there when the attack subsides.
        # All windows read the same phases, regardless of refresh rate.
        pace = self.camera.flow * self.live if self.music else float(fr.any())
        target = (.20 + 1.18 * self.audio + .85 * self._accents) * pace
        self._speed += (target - self._speed) * (1. - np.exp(-dt * 9.))
        self.drift += self._speed * dt
        if audible and self.music:
            self._backing_drift += self._speed * (dt * self.score.backing_rate)
            self._rest_clock += self._speed[3] * dt * self.score.backing_rate * (1. - self.score.rest)
        self.peaks = np.maximum(self.bands, self.peaks - 0.7 * dt)
        self.intensity = float(f.intensity)
        self.hit = float(hit)
        self.pan = float(getattr(f, "pan", 0.0))
        lin = (fr[:, :3].astype(np.float32) / 255.0) ** 2.2
        self.avg[:3] = lin.mean(axis=0)
        self.avg[3] = float(lin.max()) if n else 0.0
        self._flow(fr, n)
        self.fed = t

    def _variation(self):
        # Each section gets a repeatable arrangement. On long passages
        # move to the next variation every eight bars.
        return ((self.seed % 9973) / 9973. * 7. + self.parts * .381 + (self._bars // 8) * .618) % 1.

    def _dynamics(self, f, dt, audio_driven):
        """Set the size of the reaction without delaying its attack.

        The analyzer normalizes each frequency separately. Even an almost
        inaudible pad can fill those meters. Use the level before that gain
        control, and keep punchy drums at low playback volumes via crest.
        """
        if not audio_driven:
            self.activity = 1.0
            self._body_db = self._peak_db = None
            return not f.silent
        db = f.level_db
        if f.silent or db < -62.0:
            # The beat tracker deliberately coasts through short rests.
            # Let the existing light die away, without lighting new beats.
            self.activity = 0. if self._body_db is None else max(0., self.activity - dt * 4.)
            if not self.activity:
                self._body_db = self._peak_db = None
            return False

        start = self._body_db is None
        if start:
            self._peak_db = self._body_db = db
        self._body_db += (db - self._body_db) * (1. - np.exp(-dt / .65))
        self._peak_db = max(db, self._peak_db - dt * 12.)

        def ramp(x, low, high):
            v = min(1., max(0., (x - low) / (high - low)))
            return v * v * (3. - 2. * v)

        peak = self._peak_db
        loud = ramp(peak, -42., -20.)
        crest = ramp(peak - self._body_db, 4., 10.) * ramp(peak, -52., -34.)
        if f.song_energy >= 0.:
            # The map can soften a quiet passage, never veto a loud return.
            loud *= .55 + .45 * max(ramp(f.song_energy, .07, .42), ramp(peak, -30., -20.))
        target = .09 + .91 * max(loud, crest)
        # A strong returning note opens the rig on this frame. Let it
        # settle more slowly between notes to avoid pumping with every gap.
        if start or target >= self.activity:
            self.activity = target
        else:
            self.activity += (target - self.activity) * (1. - np.exp(-dt / .24))
        return True

    def _move_layers(self, dt):
        """Large displacements follow the attack with a short, critically damped spring.

        Light still responds on the first frame. Integrate the exact solution
        for a constant target over one audio tick, including after a stall.
        """
        target = self._accents.copy()
        target[3] = self.build - .35 * self.impact
        rate = 39. / self._tscale
        decay = np.exp(-rate * dt)
        offset = self.flex - target
        slope = self._velocity + rate * offset
        self.flex[:] = target + (offset + slope * dt) * decay
        self._velocity[:] = (self._velocity - rate * slope * dt) * decay

    def _voices(self, fast, rise, dt):
        """Track live height, falling crest, short attack and sustained level per band.

        A held pad settles into the background. The next note in that same
        band can still lift the crest. Gravity follows the tempo, independent
        of the number of displays and the time between draws.
        """
        live, crest, attack, bed = self.voices.T
        step = dt / self._tscale
        bed += (fast - bed) * (1. - np.exp(-dt / .48))
        attack *= np.exp(-step / .106)
        np.maximum(attack, np.clip((rise - .035) * 2.45, 0., 1.), out=attack)
        target = np.minimum(1., .57 * fast + .57 * np.maximum(fast - bed, 0.) + .19 * attack)
        live[:] = np.maximum(target, live * np.exp(-step / .109))
        # Integrate the fall over the elapsed interval. A sustained peak
        # brings its velocity back to zero before the next release.
        crest -= (self._fall + 6. * step) * step
        self._fall += 12. * step
        self._fall[crest <= live] = 0.
        np.maximum(crest, live, out=crest)

    def _attacks(self, f, samples, dt) -> float:
        """Fast light cues, independent of the slower LED wash and song map.

        Light a new note even if it isn't a drum. A sustained band has no
        attack, and any one hit can only raise a channel to full once.
        """
        if not self.live_to or not self.music:
            self._accents.fill(0)
            self._band_ref.fill(0)
            self._voices(0., 0., dt)
            return 0.
        fast = np.asarray(f.bands_fast, np.float32)
        rise = np.maximum(0., fast - self._band_ref)
        self._voices(fast, rise, dt)
        self._band_ref[:] = np.maximum(fast, self._band_ref * np.exp(-dt / .18))
        # A fast edge stays narrow even when the spectrum has a long tail.
        self.bands[:] = np.minimum(1., .78 * self.bands + .22 * fast + .34 * rise)
        bass = float(rise[:6].mean())
        note = float(rise[6:16].mean())
        air = float(rise[16:].mean())
        # The newest quarter of the waveform can already contain an attack
        # while it is still at the edge of the analysis window. Use it for
        # visual accents only, never to invent beats, drum events or sections.
        edge = 0.
        if samples is not None and len(samples) >= 1536:
            x = samples[-1536:]
            recent = float(x[-384:] @ x[-384:])
            prev = float(x[:-384] @ x[:-384]) / 3.
            edge = (recent - 1.65 * prev) / (recent + .002)
        pulse = .38 if f.beat and f.beat_locked else 0.
        low = max(.5 + .5 * f.kick_strength if f.kick else pulse, 1.8 * bass - .09)
        mid = max(f.onset_strength if f.onset else 0., 2.6 * note - .10)
        high = max(1. if f.snare else .52 if f.hihat else 0., 2.5 * air - .10)
        self._accents *= np.exp(-dt / (_RELEASE * self._tscale))
        self._accents[:] = np.minimum(1., np.maximum(self._accents, (low, mid, high, edge)))
        return float(rise.max())

    def _flow(self, fr: np.ndarray, n: int):
        """Track the centre of brightness on each half of the strip to steer the flow."""
        lum = fr.max(axis=1).astype(np.float32)
        if n <= 0 or n > len(lum):                           # (the count and the frame can be one frame apart)
            n = len(lum)
        half = n // 2
        for k, (a, b) in enumerate(((0, half), (half, n))):
            seg = lum[a:b]
            tot = float(seg.sum())
            if tot < 6.0 * max(1, b - a):
                self._cent[k] = None
                self.flow[k] *= 0.9
                continue
            c = float((seg * np.arange(a, b)).sum() / tot / max(1, n))
            if self._cent[k] is not None:
                v = (c - self._cent[k]) * self.RATE          # strip lengths per second
                if abs(v) < 2.0:                             # a jump is a new light, not a moving one
                    self.flow[k] += (float(np.clip(v / 0.6, -1.0, 1.0)) - self.flow[k]) * 0.12
            self._cent[k] = c

    def _song(self, t: float, f, show: dict):
        role = show.get("role", "")
        seed, title = int(show.get("seed", 0)), show.get("title", "") or ""
        if (seed, title) != (self.seed, self.title):         # a new song
            self.seed, self.title = seed, title
            self.song_id += 1
            self.song_t = t
            self._rng = np.random.default_rng(seed)
            self.role = ""
            self.parts = self.peak_parts = 0
            self.title_ver += 1
        if show.get("scene", "") != self.scene:
            self.scene = show.get("scene", "")
            self.title_ver += 1
        if role != self.role:
            if role in PEAKS and self.role not in PEAKS:
                self.peak_parts += 1
            self.role = role
            self.parts += 1
            self.part_t = t
        self.calm = bool(show.get("calm", False))
        self.music = bool(show.get("music", True))
        self.genre = show.get("genre", "")
        self.strobe = bool(show.get("strobe", True)) and not self.calm
        self.lift = float(show.get("lift", 1)) / 2.0
        self.level_to = PART_LEVEL.get(role, 0.3 + 0.5 * f.intensity)
        self.build = float(show.get("build", 0))
        self.breath = float(show.get("breath", 0))
        self.impact = float(show.get("impact", 0))
        self.drop_in = float(f.drop_in)
        roles = show.get("roles")
        if roles is not None:
            self.roles = np.asarray(roles, np.float32) ** 2.2

    def _waveform(self, samples, dt):
        """Stabilise a held note, while letting new attacks replace the trace.
        Red holds the waveform, green its low-frequency contour."""
        if samples is None or len(samples) < 1536:
            self.data[3, :, :2] = 128
            self._trace = None
            return
        x = samples[-1536:].reshape(-1, 4).mean(axis=1)
        # Find the best 256-sample window over ~11 ms of trigger positions.
        # A first zero crossing alone skips between harmonics of the same note.
        start = len(x) - self.W
        if self._trace is not None:
            dots = np.correlate(x, self._trace, "valid")
            en = np.cumsum(np.r_[0., x * x])
            norm = np.sqrt(np.maximum(1e-6, en[self.W:] - en[:-self.W]))
            score = dots / norm
            i = int(score.argmax())
            if score[i] > 0.55 and norm[i] > 0.65 * norm[-1]:
                start = i
        trace = x[start:start + self.W]
        self._trace = trace / max(float(np.linalg.norm(trace)), 1e-3)
        self._wave_peak = max(float(np.abs(trace).max()), self._wave_peak * np.exp(-dt * 1.2), 1e-3)
        # A symmetric moving average keeps the contour in phase with the sound.
        sums = np.cumsum(np.r_[0., np.pad(trace, 8, mode="edge")])
        contour = (sums[17:] - sums[:-17]) / 17
        self.data[3, :, :2] = np.clip(np.stack((trace, contour), axis=1)
                                      * (127.0 / self._wave_peak) + 128, 1, 255).astype(np.uint8)

    def bar_at(self, now: float) -> float:
        """Let the beat carry motion past a missing downbeat while we wait for confirmation."""
        progress = max(0.0, (self.beat_at(now) - self._bar_pos) / self._bar_len)
        return self._bars + progress + self._bar_carry * max(0.0, 1.0 - progress)

    def beat_at(self, now: float) -> float:
        """Beats so far. It runs on between engine frames, but not far: without frames it waits."""
        return self._beats + self.phase + min(max(now - self.phase_t, 0.0), 0.05) * self.bpm / 60.0

    def head(self, now: float) -> float:
        """Newest history row as a float that moves smoothly between rows (one row behind)."""
        frac = 0.0 if self._hist_t is None else min(1.0, max(0.0, (now - self._hist_t) * self.RATE))
        return ((self.rows - 2 + frac) % self.H) if self.rows >= 2 else 0.0

    def title_alpha(self, now: float) -> float:
        """The song title fades in when a song starts and leaves after a few seconds."""
        a = now - self.song_t - 0.6
        if not self.title or a <= 0 or a >= 8.0:
            return 0.0
        return float(min(1.0, a / 0.7) * min(1.0, (8.0 - a) / 1.5))

    def title_image(self) -> bytes:
        """Give title and artist separate lines so long artist lists don't hide the song."""
        artist, _, title = self.title.partition(" – ")
        if not title:
            title, artist = self.title, ""
        credit = "   ·   ".join(filter(None, (artist, self.scene)))
        w, h = TITLE_SIZE
        img = QImage(w, h, QImage.Format.Format_RGBA8888)
        img.fill(QColor(0, 0, 0, 0))
        qp = QPainter(img)
        qp.setRenderHint(QPainter.RenderHint.TextAntialiasing)
        qp.setPen(QColor(255, 255, 255))
        big = QFont(QGuiApplication.font())
        big.setPixelSize(76)
        big.setWeight(QFont.Weight.DemiBold)
        qp.setFont(big)
        qp.drawText(0, 0 if credit else 28, w, 99, int(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter),
                    QFontMetrics(big).elidedText(title, Qt.TextElideMode.ElideRight, w - 8))
        if credit:
            small = QFont(QGuiApplication.font())
            small.setPixelSize(43)
            qp.setFont(small)
            qp.setPen(QColor(255, 255, 255, 215))
            qp.drawText(2, 96, w, 61, int(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter),
                        QFontMetrics(small).elidedText(credit, Qt.TextElideMode.ElideRight, w - 8))
        qp.end()
        return bytes(img.constBits())[: w * h * 4]

    def uniforms(self, now, dt, size, light, look, hdr, white, peak, fb_up, fade=1.0, title=0.0, wall=0,
                 game=0.0, game_fx=None, outgoing=None, reset_particles=False, gaming=False) -> bytes:
        u = np.zeros(UBUF_SIZE // 4, np.float32)
        pos = self.beat_at(now)
        whole = int(np.floor(pos))
        cur, prev, handover, kind, inten, layer, layer_amt, rich, clock, dip = wall if isinstance(wall, tuple) else (
            wall, wall, 1.0, 0, 0.3 + 0.6 * self.level, 0, 0.0, 0.3 + 0.7 * self.level, pos, 0.0)
        ph = pos - whole
        age = lambda t: min(max(now - t, 0.0), 99.0)
        u[0:4] = (size[0], size[1], light[0], light[1])
        u[4:8] = (now - self.t0, dt, ph, self.bpm)
        u[8:12] = (age(self.kick_t), age(self.beat_t), age(self.drop_t), age(self.onset_t))
        quiet = now - self.fed > 0.5                     # no data (page just opened, engine stalled)
        u[12:16] = self.audio * (0.0 if quiet else 1.0)
        u[16:20] = (self.hit, self.intensity, self.n, 1.0 if self.has_top else 0.0)
        u[20:24] = (look, (2.0 if gaming else 1.0) if hdr else 0.0, white, peak)
        u[24:28] = (self.head(now), self.H, self.RATE, 1.0 if fb_up else 0.0)
        u[28:32] = self.avg
        u[32:56] = self.bands
        u[56:60] = (self.level, self.lift, self.build, self.drop_in)
        u[60:64] = (age(self.snare_t), age(self.hat_t), age(self.down_t), age(self.part_t))
        u[64:68] = [age(t) for t in self.kick_ts]
        u[68:72] = self.kick_seeds
        u[72:76] = [age(t) for t in self.snare_ts]
        u[76:80] = self.snare_seeds
        variation = (self.seed % 9973) / 9973.0
        u[80:84] = (0.0 if quiet else self.pan, fade, variation, (variation * 7.0 + self.parts * 0.381) % 1.0)
        u[84:88] = (self.flow[0], self.flow[1], title, self._tscale)
        u[88:91], u[92:95], u[96:99] = self.roles[0], self.roles[1], self.roles[2]
        if self.timeline is not None:
            u[95], u[99] = 1.0 - game, self.timeline.overlay_x(self.map_pos)
        # The game is composited after the scene. Keep the underlying look
        # moving through fades, including both sides of a look handover.
        activity = self.activity if self.music else 1.
        u[91] = activity
        u[16] *= activity
        u[56] *= activity
        u[100:104] = (whole % 4096, (whole - self._bar0) % 4, cur, 0.0 if quiet else self.live)
        u[104:128] = self.peaks
        u[128:132] = (prev, handover, kind, inten)
        u[132:136] = (layer, layer_amt, self.camera.pace if self.music else 1., rich)
        cw = int(np.floor(clock))
        u[136:140] = (cw % 4096, clock - cw, dip, game)
        if game_fx is not None:                       # the pad game's hits and show time light the wall
            bursts, show = game_fx
            for k, (t, x, strength) in enumerate(sorted(bursts, reverse=True)[:2]):
                u[140 + 4 * k: 143 + 4 * k] = (min(now - t, 99.0), x, strength)
            u[143] = show
        u[148:152] = (self.impact, self.breath, self.groove, float(self.strobe))
        u[152:156] = (self.bar_at(now) % 256, self.kick_amp, self.onset_amp, float(self.music))
        u[148] *= activity
        u[153:155] *= activity
        # A faster monitor can draw between audio ticks. Project at most
        # one tick from the last shared position without advancing history.
        ahead = min(age(self.fed), 1. / self.RATE)
        if not quiet and self.music:
            # Decay between engine ticks without advancing state per display.
            gain = (.30 if self.calm else 1.) * activity
            u[156:160] = self._accents * gain * np.exp(-age(self.fed) / (_RELEASE * self._tscale))
            u[160:172] = self.chroma * activity
            u[188:284] = self.voices.ravel() * gain
            u[284:288] = (self.flex + self._velocity * ahead) * gain
        u[172:176] = (self.centroid, self._snare_flight.progress(now), self._kick_flight.progress(now),
                      self.variation)
        u[176:180] = (self._snare_flight.seed, self._kick_flight.seed, reset_particles, self.opening)
        # The two live looks share a single final camera and bloom chain.
        u[180:184] = LENSES[LOOK_KEYS[look]]
        if outgoing is not None:
            start = LENSES[LOOK_KEYS[outgoing]]
            u[180:184] = start + (u[180:184] - start) * (fade * fade * (3. - 2. * fade))
        if self.calm:
            u[180:183] *= (.4, .25, 0.)
        u[184:188] = self.drift + self._speed * ahead
        if self.music:
            running = not quiet and self.live_to
            u[288:292] = self.camera.sample(ahead, running)
            # Advance on the engine clock, even when this look isn't
            # selected. Both halves of a dissolve read the same phases.
            speed = self.camera.backing_speed if running else 0.
            rate = self.score.backing_rate if running else 0.
            u[328:332] = self._backing_drift + self._speed * (rate * ahead)
            u[332:336] = (self.camera.backing_distance + speed * ahead, speed,
                          self.score.backing if running else 0., rate)
            speed = self.camera.rest_speed if running else 0.
            rest = self.score.rest if running else 0.
            u[336:340] = (self.camera.rest_distance + speed * ahead, speed, rest,
                          self._rest_clock + self._speed[3] * rate * (1. - rest) * ahead)
            if not quiet:
                self.score.write(u[292:324])
                u[324:328] = self.kick_bass
        if not quiet and self.music and self.performance is not None and self.position is not None:
            self.performance.write(u[340:448], self.position + ahead)
            u[440:448] = self.arrangement
            u[452:460] = self.colour_score
            if u[436]:
                u[460:488] = self.visual_parts
        if game and self.game is not None and self.game.on:
            g = self.game
            p = g.players[0]
            u[448:452] = (float(p.flash.max()), g.heat, g.dip,
                          float(g.mode == "band" and len(g.players)>1 and g.players[1].flash.max()>.4))
        return u.tobytes()


# the wall's cast: which patterns suit which part of a song. The quiet parts (and the start and
# the end of a song) are the wall as it always was: the strip's own light and nothing else.
WALL_CAST = {
    "calm": ["history"],
    "verse": ["blocks", "diamonds", "chase", "scanner", "checker", "ribbons", "rain", "shutters", "chevron"],
    "chorus": ["rings", "blocks", "pinwheel", "checker", "spectrum", "chevron", "diamonds"],
    "drop": ["warp", "rings", "pops", "pinwheel"],
}
WALL_SOFT = ["plasma", "mirrorball", "rain", "ribbons", "diamonds", "blocks"]      # a calm song's cast
WALL_KIN = ({"blocks", "checker", "diamonds"}, {"rings", "pinwheel", "warp"})      # these change into each other tile by tile
WALL_ROLE = {"intro": "calm", "breakdown": "calm", "idle": "calm", "verse": "verse", "": "verse", "build": "build",
             "chorus": "chorus", "drop": "drop"}
# where a part starts the first time it comes: how intense, how many of the colours, how fast the patterns step
WALL_BASE = {"calm": 0.2, "verse": 0.35, "build": 0.5, "chorus": 0.55, "drop": 0.75}
WALL_RICH = {"calm": 0.15, "verse": 0.3, "build": 0.5, "chorus": 0.7, "drop": 1.0}
WALL_PACE = {"calm": 0.5, "verse": 1.0, "build": 1.0, "chorus": 1.0, "drop": 2.0}
WALL_UP, WALL_LEVEL, WALL_DOWN, WALL_TILES = (0, 1, 2), (3, 4, 5), (6, 7), 8      # hand-over kinds (shaders/common.glsl, wallTile)


class WallShow:
    """What the light wall plays, as a show with an arc.

    Every song gets a small cast: two patterns for its verses, two for its choruses and two for
    its drops. A song opens on the strip's own light; the quiet parts go back to it.
    - A part that returns brings its pattern back a step further: more intense (the patterns
      themselves get denser, on top of brighter), with more of the show's colours. The last
      choruses and the later drops play a second pattern over the first.
    - Inside a part it grows too: it starts sparse and gains every eight bars. The last bar of
      eight runs in double time, the last half beat of sixteen is dark, and after twenty-four
      bars the part's second pattern takes over for eight.
    - A build-up keeps the pattern that is playing and winds it up: twice, then four times as fast.
    - A drop cuts straight in (the wall bursts out of the middle) and keeps its pattern for at
      least eight bars; every other part change takes a beat, and changes inside a part start
      two beats early so that they land on the one. Going up in the song a pattern opens from
      the middle, going down it closes in or falls away.
    - Phrases are counted in the song's own bars (not every bar is four beats).
    - A learned song knows what comes: the next part's pattern starts a beat early and is there
      on the one, and a part of under four bars gets no pattern of its own: the one that plays
      steps up or down for that moment."""

    def __init__(self):
        self.cur = self.prev = 0
        self.t, self.dur, self.kind = -1e9, 1.0, 0
        self.intensity = self._i_to = 0.3
        self.rich = self._rich_to = 0.3
        self.layer, self.layer_amt, self._layer_to = 0, 0.0, 0.0
        self.dip = 0.0
        self.clock = 0.0                      # the patterns' own beat count
        self._pace, self._off = 1.0, 0.0
        self._it = 0.0
        self._key = None                      # (song, calm): what the cast was made for
        self._cast: dict = {}
        self._visits: dict = {}
        self._role, self._n = None, 0
        self._base = self._rich0 = 0.3
        self._drops = 0
        self._beat0 = self._song0 = 0.0
        self._bar0 = 0.0                      # the bar line this part started on
        self._ahead = -1e9                    # until then the next part's pattern is already coming in (a learned song)

    def go(self, idx: int, now: float, dur: float, up: int = 0):
        """Hand over to pattern idx in dur seconds; up: the song goes up (1), down (-1) or stays level."""
        if idx == self.cur:
            return
        a, b = WALL_KEYS[self.cur], WALL_KEYS[idx]
        if any(a in kin and b in kin for kin in WALL_KIN):
            self.kind = WALL_TILES
        else:
            kinds = WALL_UP if up > 0 else (WALL_DOWN if up < 0 else WALL_LEVEL)
            self.kind = kinds[self._n % len(kinds)]
        self.prev, self.cur, self.t, self.dur = self.cur, idx, now, max(dur, 0.0)
        self._n += 1

    def solo(self, idx: int, st: VisState, now: float):
        """One pattern only (you picked it): as big as the part of the song."""
        self.go(idx, now, 120.0 / max(st.bpm, 40.0))
        self.intensity = 0.3 + 0.6 * st.level
        self.rich = 0.3 + 0.7 * st.level
        self.layer_amt = self.dip = 0.0
        self.clock = st.beat_at(now)
        self._key = None

    def _casting(self, st: VisState):
        import random
        rng = random.Random(st.seed)
        used, cast = set(), {"calm": [0, 0]}
        for role in ("drop", "chorus", "verse"):
            pool = WALL_SOFT if st.calm else WALL_CAST[role]
            fresh = [k for k in pool if k not in used] or pool
            a = rng.choice(fresh)
            used.add(a)
            b = rng.choice([k for k in pool if k not in used] or [k for k in pool if k != a])
            used.add(b)
            cast[role] = [WALL_KEYS.index(a), WALL_KEYS.index(b)]
        self._cast, self._visits = cast, {}

    def _set_pace(self, pace: float, pos: float):
        if pace != self._pace:                 # keep the clock running on from where it is, still on the beat
            self._off = round(self.clock - pos * pace)
            self._pace = pace

    def _enter(self, role: str, st: VisState, now: float, pos: float, beat: float):
        was = self._i_to
        self._role = role
        self._beat0 = pos
        self._bar0 = float(round(st.bar_at(now)))                         # the bar line this part starts on
        if role == "build":
            # wind up what is playing; out of a quiet part the verse's pattern opens from the middle
            self._base = max(self._i_to, WALL_BASE["build"])
            self._rich0 = max(self._rich_to, WALL_RICH["build"])
            self._layer_to = 0.0
            if self.cur == 0:
                self.go(self._cast["verse"][0], now, 4 * beat, 1)
            return
        self._visits[role] = n = self._visits.get(role, 0) + 1
        self._base = min(1.0, WALL_BASE[role] + 0.1 * (n - 1) + 0.1 * st.lift)
        self._rich0 = min(1.0, WALL_RICH[role] + 0.08 * (n - 1))
        self._i_to = self._base - 0.05
        up = 1 if self._i_to > was + 0.08 else (-1 if self._i_to < was - 0.08 else 0)
        self.go(self._cast[role][0], now, 0.0 if role == "drop" else beat, up)
        # the finale: the last choruses carry the drop's pattern on top, a later drop its own second one
        self.layer, self._layer_to = 0, 0.0
        if role == "chorus" and (n >= 3 or (n >= 2 and st.lift >= 1.0)):
            self.layer, self._layer_to = self._cast["drop"][0], 0.6
        elif role == "drop" and n >= 2:
            self.layer, self._layer_to = self._cast["drop"][1], 0.5
        if role == "drop":                     # a drop is there at once
            self.intensity, self.rich, self.layer_amt = self._i_to, self._rich0, self._layer_to

    def run(self, st: VisState, now: float):
        beat = 60.0 / max(st.bpm, 40.0)
        bar = st._bar_len * beat                                # seconds
        pos = st.beat_at(now)
        new_song = (st.song_id, st.calm) != self._key
        if new_song:
            self._key = (st.song_id, st.calm)
            self._casting(st)
            self._role, self._song0, self._ahead = None, pos, -1e9
        if pos < self._beat0 - 8 or pos < self._song0:         # the beat count started over
            self._beat0 = self._song0 = pos
            self._bar0 = min(self._bar0, float(round(st.bar_at(now))))
        role = WALL_ROLE.get(st.role, "verse")
        if not st.role and pos - self._song0 < 32:             # a song opens on the strip's own light
            role = "calm"
        pbar = max(0.0, st.bar_at(now) - self._bar0)            # bars into this part
        to_line = (1.0 - pbar % 1.0) * st._bar_len              # beats until the next bar line
        aside = None
        if role == "drop" or st.drops != self._drops:
            self._ahead = -1e9
        if now < self._ahead:
            pass                                                # the next part is already coming in
        elif role == "drop" and self._role == "drop" and st.drops != self._drops:
            self._enter(role, st, now, pos, beat)               # the drop hits again: a step further
            pbar = 0.0
        elif role != self._role:
            if (self._role is not None and not new_song and role not in ("drop", "build")
                    and 0 < st.part_len < 4 * bar - 0.2):
                # a part of under four bars (a learned song knows): no new pattern for that, the
                # one that plays steps up or down for a moment
                aside = role
            elif self._role == "drop" and role == "chorus" and st.drops == self._drops and pbar < 8 - 1.0 / st._bar_len:
                pass                                            # a drop keeps its pattern for eight bars
            elif (new_song or self._role is None or role == "drop" or st.drops != self._drops
                  or pos - self._beat0 >= 4):
                self._enter(role, st, now, pos, beat)
                pbar = max(0.0, st.bar_at(now) - self._bar0)
        elif (0 < st.part_left < beat and st.next_role and st.next_len >= 4 * bar - 0.2):
            # a learned song knows the next part: its pattern starts a beat early and is there on the one
            nxt = WALL_ROLE.get(st.next_role, "verse")
            if nxt not in (self._role, "drop"):
                self._enter(nxt, st, now, pos, beat)
                if self.t == now:                               # (a new pattern did start)
                    self.dur = max(st.part_left, 1e-3)
                self._ahead = now + st.part_left + 0.25
                role, pbar = nxt, 0.0
        self._drops = st.drops
        mine = self._role or "calm"
        pace, dip = WALL_PACE[mine] * (0.5 if st.calm and mine != "calm" else 1.0), 0.0
        if mine == "build":
            self._i_to = min(1.0, self._base + 0.25 * st.build)
            self._rich_to = min(1.0, self._rich0 + 0.3 * st.build)
            pace = 1.0 if st.build < 0.5 else (2.0 if st.build < 0.8 else 4.0)
        else:
            phrase, at = int(pbar // 8), pbar % 8
            self._i_to = min(1.0, self._base - 0.05 + 0.05 * min(phrase, 3))
            self._rich_to = min(1.0, self._rich0 + 0.05 * min(phrase, 2))
            if aside:
                self._i_to = min(1.0, max(0.12, self._i_to + 0.6 * (WALL_BASE[aside] - WALL_BASE[mine])))
                self._rich_to = min(1.0, max(0.12, self._rich_to + 0.6 * (WALL_RICH[aside] - WALL_RICH[mine])))
                if aside == "calm":
                    pace *= 0.5
            elif mine != "calm" and now >= self._ahead:
                # the part's second pattern plays bars 25 to 32 (and every 32 bars after that); the
                # change starts two beats before the bar line
                self.go(self._cast[mine][1 if int((pbar + 2.0 / st._bar_len) // 8) % 4 == 3 else 0], now, 2 * beat)
                if at >= 7 and pace <= 1.0:
                    pace *= 2.0                                 # the last bar of eight: double time
                if phrase % 4 == 1 and at >= 7 and now - self.t > self.dur:
                    # A small breath at the phrase boundary, never a blackout
                    # on a held chord or an unconfirmed bar line.
                    dip = max(0.0, 1.0 - 2 * to_line) * 0.42 * st.groove * (1.0 - st.impact)
        self._set_pace(pace, pos)
        self.clock = pos * self._pace + self._off
        self.dip = dip
        dt = min(0.1, max(0.0, now - self._it))
        self._it = now
        k = min(1.0, dt * 2.0)
        self.intensity += (self._i_to - self.intensity) * k
        self.rich += (self._rich_to - self.rich) * k
        self.layer_amt += (self._layer_to - self.layer_amt) * k

    def state(self, now: float) -> tuple:
        blend = min(1.0, max(0.0, (now - self.t) / self.dur)) if self.dur else 1.0
        return (self.cur, self.prev, float(blend), self.kind,
                float(self.intensity), self.layer, float(self.layer_amt), float(self.rich), float(self.clock),
                float(self.dip))


# =============================================================================== GPU passes
def _load_shader(name: str) -> QShader:
    with open(os.path.join(SHADER_DIR, name + ".qsb"), "rb") as fh:
        s = QShader.fromSerialized(fh.read())
    if not s.isValid():
        raise RuntimeError(f"bad shader {name}")
    return s


def _light_sizes(size: QSize, full_detail: bool):
    """Keep pixel centres aligned up to UHD, including portrait and ultrawide displays."""
    w, h = size.width(), size.height()
    previous = None
    for pixels in LIGHT_BUDGETS if full_detail else LIGHT_BUDGETS[-1:]:
        scale = min(1., math.sqrt(pixels / (w * h)))
        candidate = QSize(max(1, round(w * scale)), max(1, round(h * scale)))
        if candidate != previous:
            yield candidate
            previous = candidate


class Pipeline:
    """Everything the visualizer draws with, except the place the picture ends up (a window's
    swapchain, or a texture in tools/render_vis.py). Per frame:
    light (particles, surfaces, feedback) -> composite (full size, linear HDR) -> bloom chain
    (1/2 .. 1/32) -> final (glow, camera, title, tone map) into the target."""

    def __init__(self, rhi: QRhi, state: VisState):
        r = self.rhi = rhi
        self.state = state
        self.vs = _load_shader("fullscreen.vert")
        fs = {n: _load_shader(n + ".frag") for n in ("light", "composite", "down", "final")}
        self.fs_final = fs["final"]
        # Two light histories let the outgoing look keep moving through a
        # dissolve. The full size scene and the bloom chain are shared.
        self.ubuf = [r.newBuffer(QRhiBuffer.Type.Dynamic, QRhiBuffer.UsageFlag.UniformBuffer, UBUF_SIZE)
                     for _ in range(2)]
        for buf in self.ubuf:
            buf.create()
        self.data_tex = r.newTexture(QRhiTexture.Format.RGBA8, QSize(VisState.W, 4))
        self.hist_tex = r.newTexture(QRhiTexture.Format.RGBA8, QSize(VisState.W, VisState.H))
        self.spectral_tex = r.newTexture(QRhiTexture.Format.R8, QSize(24, VisState.H))
        self.title_tex = r.newTexture(QRhiTexture.Format.RGBA8, QSize(*TITLE_SIZE))
        self.map_tex = r.newTexture(QRhiTexture.Format.RGBA8, QSize(*SongTimeline.OVERLAY_SIZE))
        self._timeline = None
        self.game_tex = r.newTexture(QRhiTexture.Format.RGBA8, QSize(*GAME_SIZE))
        self.game_view = GameView()
        self.game_a = 0.0                     # how much of the pad game shows (it fades in and out)
        for t in (self.data_tex, self.hist_tex, self.spectral_tex, self.title_tex, self.game_tex, self.map_tex):
            t.create()
        clamp = QRhiSampler.AddressMode.ClampToEdge
        lin_f, none_f = QRhiSampler.Filter.Linear, QRhiSampler.Filter.None_
        self.smp = r.newSampler(lin_f, lin_f, none_f, clamp, clamp)
        self.smp.create()
        self.hist_smp = r.newSampler(lin_f, lin_f, none_f, clamp, QRhiSampler.AddressMode.Repeat)
        self.hist_smp.create()
        fmt = QRhiTexture.Format.RGBA16F
        if not r.isTextureFormatSupported(fmt):
            fmt = QRhiTexture.Format.RGBA8
        # Two pairs of ping-pong light buffers, then scene and bloom.
        self.tex = [r.newTexture(fmt, QSize(16, 16), 1, QRhiTexture.Flag.RenderTarget)
                    for _ in range(5 + BLOOM_LEVELS)]
        for t in self.tex:
            t.create()
        self.rt = [r.newTextureRenderTarget(QRhiTextureRenderTargetDescription(QRhiColorAttachment(t)))
                   for t in self.tex]
        self.rp = self.rt[0].newCompatibleRenderPassDescriptor()
        for rt in self.rt:
            rt.setRenderPassDescriptor(self.rp)
            rt.create()
        self.light, self.scene, self.bloom = self.tex[:4], self.tex[4], self.tex[5:]
        st = QRhiShaderResourceBinding.StageFlag.FragmentStage
        B = QRhiShaderResourceBinding

        self.srbs = []

        def srb(bank, *textures):
            o = r.newShaderResourceBindings()
            o.setBindings([B.uniformBuffer(0, st, self.ubuf[bank])] +
                          [B.sampledTexture(i + 1, st, t, smp) for i, (t, smp) in enumerate(textures)])
            o.create()
            self.srbs.append(o)
            return o

        self.srb_comp = [srb(i // 2, (self.data_tex, self.smp), (self.hist_tex, self.hist_smp),
                             (t, self.smp), (self.spectral_tex, self.hist_smp))
                         for i, t in enumerate(self.light)]
        self.srb_light = [self.srb_comp[i ^ 1] for i in range(4)]  # reads the other light buffer of this pair
        self.srb_down = [[srb(b, (src, self.smp)) for src in [self.scene] + self.bloom[:-1]] for b in range(2)]
        final = [self.scene] + self.bloom + [self.title_tex, self.game_tex, self.map_tex]
        self.srb_final = [srb(b, *[(t, self.smp) for t in final]) for b in range(2)]
        self.p_light = self._pipeline(self.rp, fs["light"], self.srb_light[0])
        self.p_comp = self._pipeline(self.rp, fs["composite"], self.srb_comp[0], blend=True)
        self.p_down = self._pipeline(self.rp, fs["down"], self.srb_down[0][0])
        self.size = QSize()
        self.light_size = QSize()
        self._full_detail = True
        self.bloom_sizes = [QSize(16, 16)] * BLOOM_LEVELS
        self.clear = True                 # start the feedback from black (new buffers, new look)
        self._cur = 0
        self._ver = self._title_ver = -1
        self._hist_rows = 0
        self._bank = 0
        self._look = self._outgoing = self._motion_id = None
        self.nebula = None
        self._epoch = None

    def _pipeline(self, rp, frag, srb, blend=False):
        p = self.rhi.newGraphicsPipeline()
        p.setShaderStages([QRhiShaderStage(QRhiShaderStage.Type.Vertex, self.vs),
                           QRhiShaderStage(QRhiShaderStage.Type.Fragment, frag)])
        p.setVertexInputLayout(QRhiVertexInputLayout())
        p.setShaderResourceBindings(srb)
        p.setRenderPassDescriptor(rp)
        if blend:
            b = QRhiGraphicsPipeline.TargetBlend()
            b.enable = True
            b.srcColor = QRhiGraphicsPipeline.BlendFactor.SrcAlpha
            b.dstColor = QRhiGraphicsPipeline.BlendFactor.OneMinusSrcAlpha
            p.setTargetBlends([b])
        if not p.create():
            raise RuntimeError("pipeline")
        return p

    def final_pipeline(self, rp):
        """The final pass for one kind of target (a swapchain's or a texture's render pass)."""
        return self._pipeline(rp, self.fs_final, self.srb_final[0])

    def ensure(self, size: QSize, full_detail: bool = True):
        """Allocate once per output size and quality choice, including after a fallback."""
        if size == self.size and full_detail == self._full_detail:
            return
        w, h = size.width(), size.height()
        self.bloom_sizes = [QSize(max(8, w >> (i + 1)), max(8, h >> (i + 1))) for i in range(BLOOM_LEVELS)]
        # Reserve the native scene first. Only the history textures can step
        # down on a memory-constrained GPU. Both banks must have the same size
        # so a change of look never reallocates or drops the outgoing image.
        for t, sz in zip([self.scene] + self.bloom, [size] + self.bloom_sizes):
            if t.pixelSize() != sz:
                t.setPixelSize(sz)
                if not t.create():
                    raise RuntimeError("Couldn't allocate the visualizer scene")
        for candidate in _light_sizes(size, full_detail):
            if candidate == self.light_size:
                break
            self.clear = True
            for t in self.light:
                t.setPixelSize(candidate)
            if all(t.create() for t in self.light):
                self.light_size = candidate
                break
            # A failed create() leaves pixelSize() set to the requested size.
            # Release partial allocations before trying the next smaller set.
            for t in self.light:
                t.destroy()
            self.light_size = QSize()
        else:
            raise RuntimeError("Couldn't allocate visualizer effects")
        for o in self.rt + self.srbs:
            if not o.create():
                raise RuntimeError("Couldn't bind visualizer textures")
        self.size = QSize(size)
        self._full_detail = full_detail

    def _upload(self, u, now: float = 0.0, dt: float = 0.0):
        st = self.state
        g = st.game
        on = g is not None and g.on
        self.game_a = min(1.0, self.game_a + dt / 0.25) if on else max(0.0, self.game_a - dt / 0.25)
        if self.game_a > 0.0 and g is not None:       # the pad game: its picture is new every frame
            d = QRhiTextureSubresourceUploadDescription(self.game_view.paint(g, now, st.data[2]))
            u.uploadTexture(self.game_tex, QRhiTextureUploadDescription(QRhiTextureUploadEntry(0, 0, d)))
        if self._ver != st.version:
            self._ver = st.version
            d = QRhiTextureSubresourceUploadDescription(st.data.tobytes())
            u.uploadTexture(self.data_tex, QRhiTextureUploadDescription(QRhiTextureUploadEntry(0, 0, d)))
        if self._title_ver != st.title_ver:
            self._title_ver = st.title_ver
            d = QRhiTextureSubresourceUploadDescription(st.title_image())
            u.uploadTexture(self.title_tex, QRhiTextureUploadDescription(QRhiTextureUploadEntry(0, 0, d)))
        if self._timeline is not st.timeline:
            if st.timeline is not None:
                image = st.timeline.overlay_image()
                d = QRhiTextureSubresourceUploadDescription(bytes(image.constBits()))
                u.uploadTexture(self.map_tex, QRhiTextureUploadDescription(QRhiTextureUploadEntry(0, 0, d)))
            self._timeline = st.timeline
        new = st.rows - self._hist_rows
        if new <= 0:
            return
        # A complete 24-band ring is only 6 KiB, even after a seek.
        d = QRhiTextureSubresourceUploadDescription(st.spectral.tobytes())
        u.uploadTexture(self.spectral_tex, QRhiTextureUploadDescription(QRhiTextureUploadEntry(0, 0, d)))
        if new >= 24 or self._hist_rows == 0:
            d = QRhiTextureSubresourceUploadDescription(st.hist.tobytes())
            u.uploadTexture(self.hist_tex, QRhiTextureUploadDescription(QRhiTextureUploadEntry(0, 0, d)))
        else:
            entries = []
            for k in range(self._hist_rows, st.rows):
                row = k % VisState.H
                d = QRhiTextureSubresourceUploadDescription(st.hist[row].tobytes())
                d.setSourceSize(QSize(VisState.W, 1))
                d.setDestinationTopLeft(QPoint(0, row))
                entries.append(QRhiTextureUploadEntry(0, 0, d))
            desc = QRhiTextureUploadDescription()
            desc.setEntries(entries)
            u.uploadTexture(self.hist_tex, desc)
        self._hist_rows = st.rows

    def _handover(self, look, epoch, fade):
        if self._motion_id != self.state.motion_id:
            self._motion_id = self.state.motion_id
            self.clear = True
        if self.clear or fade >= 1:
            self._outgoing = None
        if (look, epoch) != (self._look, self._epoch):
            if not self.clear and fade < 1:
                # If a second switch comes early, keep the most recent look.
                self._outgoing = self._look
                self._bank ^= 1
            self._look, self._epoch = look, epoch
            self.clear = True
        return fade if self._outgoing is not None else 1.0

    def draw(self, cb, target, p_final, now: float, dt: float, look: int, fade: float = 1.0, epoch=None,
             hdr: bool = False, white: float = 1.0, peak: float = 1.0, title: float = 0.0, after=None,
             wall=0, gaming=False):
        """Record one frame into `target` (already sized like the last ensure()). `after` is a
        resource batch to run when the final pass ends (a readback)."""
        r = self.rhi
        size, ls = self.size, self.light_size
        fade = self._handover(look, epoch, fade)
        bank = self._bank
        galaxy = look == NEBULA or self._outgoing == NEBULA
        if galaxy and self.nebula is None:
            from .nebula import Nebula
            self.nebula = Nebula(r, self.rp, self.vs, self.ubuf, self.data_tex, self.smp)
        u = r.nextResourceUpdateBatch()
        self._upload(u, now, dt)
        values = self.state.uniforms(
            now, dt, (size.width(), size.height()), (ls.width(), ls.height()), look, hdr, white, peak,
            r.isYUpInFramebuffer(), fade, title, wall, self.game_a,
            (self.game_view.bursts, self.game_view.show) if self.game_a > 0.0 else None,
            outgoing=self._outgoing, reset_particles=self.clear and look == NEBULA, gaming=gaming)
        u.updateDynamicBuffer(self.ubuf[bank], 0, values)
        if self._outgoing is not None:
            old = np.frombuffer(values, np.float32).copy()
            old[20], old[81] = self._outgoing, 1.0  # cfg.x, fx.y
            u.updateDynamicBuffer(self.ubuf[1 - bank], 0, old.tobytes())
        cur = 2 * bank + self._cur
        self._cur ^= 1
        black = QColor(0, 0, 0, 255)
        ds = QRhiDepthStencilClearValue(1.0, 0)

        def run(rt, pipeline, srb, sz, batch=None, end=None, under=None, stars=None):
            cb.beginPass(rt, black, ds, batch)
            cb.setGraphicsPipeline(pipeline)
            cb.setViewport(QRhiViewport(0, 0, sz.width(), sz.height()))
            if under is not None:
                cb.setShaderResources(under)
                cb.draw(3)
            cb.setShaderResources(srb)
            cb.draw(3)
            if stars is not None:
                self.nebula.draw(cb, sz, stars)
            if end is not None:
                cb.endPass(end)
            else:
                cb.endPass()
        if self.clear:
            self.clear = False
            cb.beginPass(self.rt[cur ^ 1], black, ds, u)
            cb.endPass()
            u = None
        if galaxy:
            # Keep the outgoing galaxy alive through the dissolve. Evolve
            # the particle state only once, even during a handover.
            if u is not None:
                cb.resourceUpdate(u)
                u = None
            self.nebula.step(cb, bank if look == NEBULA else 1 - bank)
        run(self.rt[cur], self.p_light, self.srb_light[cur], ls, u, stars=bank if look == NEBULA else None)
        under = None
        if self._outgoing is not None:
            run(self.rt[cur ^ 2], self.p_light, self.srb_light[cur ^ 2], ls,
                stars=1 - bank if self._outgoing == NEBULA else None)
            under = self.srb_comp[cur ^ 2]
        run(self.rt[4], self.p_comp, self.srb_comp[cur], size, under=under)
        for i in range(BLOOM_LEVELS):
            run(self.rt[5 + i], self.p_down, self.srb_down[bank][i], self.bloom_sizes[i])
        run(target, p_final, self.srb_final[bank], size, end=after)

    def release(self):
        if self.nebula is not None:
            self.nebula.release()
            self.nebula = None
        for name in ("p_light", "p_comp", "p_down", "srbs", "rt", "rp", "tex", "ubuf", "data_tex", "hist_tex",
                     "spectral_tex", "title_tex", "game_tex", "map_tex", "smp", "hist_smp"):
            obj = getattr(self, name, None)
            for o in (obj if isinstance(obj, list) else [obj]):
                try:
                    o.destroy()
                except Exception:
                    pass
            setattr(self, name, None)


# =============================================================================== render window
class VisWindow(QWindow):
    """Native window that renders the visualizer with Direct3D 11 through QRhi."""
    toggle_fullscreen = Signal()
    leave_fullscreen = Signal()
    step_look = Signal(int)
    failed = Signal(str)

    def __init__(self, page, fullscreen: bool = False, vsync: bool = True):
        super().__init__()
        self.page = page
        self.state = page.state
        self.fullscreen = fullscreen
        self.vsync = vsync
        self.setSurfaceType(QSurface.SurfaceType.Direct3DSurface)
        self.setFlag(Qt.WindowType.FramelessWindowHint, fullscreen)
        self.rhi = None
        self.pipe: Pipeline | None = None
        self.sc = None
        self.error = ""
        self.active = True
        self.hdr = False
        self.gaming = GamingOutput()
        self._gaming_display = ""
        self._gaming_attempted = False
        self.last_output = ""
        self.white = 1.0                  # scRGB value of SDR white
        self.peak = 4.0                   # highlight peak in SDR-white units
        self.white_nits = 80.0
        self.peak_nits = 0.0
        self._sc_dirty = False
        self._last = 0.0
        self._fps_n, self._fps_t = 0, time.perf_counter()
        self.fps = 0.0
        self.cpu_ms = 0.0
        self.profile = None              # list -> per-frame timings (tests)
        self.screenChanged.connect(lambda *_: self._mark_sc_dirty())
        if fullscreen:
            QGuiApplication.instance().applicationStateChanged.connect(self._app_state_changed)
            self._cursor_timer = QTimer(self)
            self._cursor_timer.setSingleShot(True)
            self._cursor_timer.timeout.connect(lambda: self.setCursor(QCursor(Qt.CursorShape.BlankCursor)))
            self._cursor_timer.start(1500)

    # ------------------------------------------------------------------ setup
    def _mark_sc_dirty(self):
        self._sc_dirty = True
        self.requestUpdate()

    def _suspend_gaming(self):
        self.gaming.stop()
        self._gaming_attempted = False

    def _app_state_changed(self, state):
        if state != Qt.ApplicationState.ApplicationActive:
            self._suspend_gaming()
        elif self.active:
            self.requestUpdate()

    def _init(self) -> bool:
        try:
            self.rhi = QRhi.create(QRhi.Implementation.D3D11, QRhiD3D11InitParams())
        except Exception:
            self.rhi = None
        if self.rhi is None:
            self._fail("Direct3D 11 isn't available on this PC")
            return False
        try:
            self.pipe = Pipeline(self.rhi, self.state)
            self._make_swapchain()
            return True
        except Exception as e:                       # pragma: no cover - driver trouble
            self._fail(f"Couldn't start the GPU renderer: {e}")
            self.release()
            return False

    def _fail(self, msg: str):
        self.error = msg
        self.failed.emit(msg)

    def _display(self):
        o = output_for_window(int(self.winId())) or output_for_screen(self.screen())
        if o and o["hdr"]:
            self.white_nits = sdr_white(o["name"])
            self.peak_nits = o["peak"] if o["peak"] > 100 else 1000.0
            self.peak_nits = min(self.peak_nits, 1600.0)
        else:
            self.white_nits, self.peak_nits = 80.0, 0.0
        return o

    def _make_swapchain(self):
        r = self.rhi
        o = self._display()
        sc = r.newSwapChain()
        sc.setWindow(self)
        if not self.vsync:
            sc.setFlags(QRhiSwapChain.Flag.NoVSync)
        want_hdr = self.page.hdr_wanted() and bool(o and o["hdr"])
        hdr_ok = want_hdr and sc.isFormatSupported(QRhiSwapChain.Format.HDRExtendedSrgbLinear)
        sc.setFormat(QRhiSwapChain.Format.HDRExtendedSrgbLinear if hdr_ok else QRhiSwapChain.Format.SDR)
        self.rp2 = sc.newCompatibleRenderPassDescriptor()
        sc.setRenderPassDescriptor(self.rp2)
        self.sc = sc
        self.hdr = hdr_ok
        self._gaming_display = o["name"] if hdr_ok and self.fullscreen and self.page.gaming_wanted() else ""
        self.white = self.white_nits / 80.0 if hdr_ok else 1.0
        # The regular HDR shader applies its own minimum headroom. Gaming
        # should respect the calibrated peak even when SDR white is high.
        self.peak = max(1.0, self.peak_nits / max(self.white_nits, 1.0)) if hdr_ok else 1.0
        self._sc_ok = sc.createOrResize()
        self.p2 = self.pipe.final_pipeline(self.rp2)
        self._sc_dirty = False

    def _drop_swapchain(self):
        self._suspend_gaming()
        for name in ("p2", "sc", "rp2"):
            obj = getattr(self, name, None)
            if obj is not None:
                obj.destroy()
                setattr(self, name, None)

    def rebuild(self):
        """Display or HDR setting changed: new swapchain on the next frame."""
        self._mark_sc_dirty()

    def release(self):
        self._drop_swapchain()
        if self.pipe is not None:
            self.pipe.release()
            self.pipe = None
        self.rhi = None

    # ------------------------------------------------------------------ frames
    def render(self):
        """One frame, then ask for the next. The loop lives on requestUpdate(), so a frame that
        raises must still ask: otherwise the picture stands still until a resize or a move
        happens to ask for one."""
        if self.rhi is None or self.pipe is None or not self.active or not self.isExposed():
            return
        try:
            self._render()
        except Exception:
            self._log_error()
        if self.active:
            self.requestUpdate()

    _logged: set = set()

    @classmethod
    def _log_error(cls):
        """Write the traceback to ERROR_LOG, each distinct one once per run."""
        tb = traceback.format_exc()
        if tb in cls._logged:
            return
        cls._logged.add(tb)
        try:
            os.makedirs(os.path.dirname(ERROR_LOG), exist_ok=True)
            with open(ERROR_LOG, "a", encoding="utf-8") as fh:
                fh.write(time.strftime("%Y-%m-%d %H:%M:%S ") + tb + "\n")
        except OSError:
            pass

    def _render(self):
        t_cpu = time.perf_counter()
        if self._sc_dirty or self.sc is None:
            self._drop_swapchain()
            self._make_swapchain()
        sc = self.sc
        t_a = time.perf_counter()
        if sc.currentPixelSize() != sc.surfacePixelSize() or not self._sc_ok:
            self._sc_ok = sc.createOrResize()
            if not self._sc_ok:
                return
        size = sc.currentPixelSize()
        if size.isEmpty():
            return
        # Try once per foreground session, outside beginFrame/endFrame.
        if self._gaming_display and not self._gaming_attempted and (
                QGuiApplication.applicationState() == Qt.ApplicationState.ApplicationActive):
            self._gaming_attempted = True
            self.gaming.start(self._gaming_display)
        t_b = time.perf_counter()
        try:
            self.pipe.ensure(size, self.page.full_detail_wanted())
        except RuntimeError as e:
            self._fail(str(e))
            self.release()
            return
        r = self.rhi
        t_c = time.perf_counter()
        res = r.beginFrame(sc)
        t_d = time.perf_counter()
        if res == QRhi.FrameOpResult.FrameOpSwapChainOutOfDate:
            self._sc_ok = sc.createOrResize()
            return  # the next update sizes every pass for the new swapchain
        if res == QRhi.FrameOpResult.FrameOpDeviceLost:
            self.release()
            self._init()
            return
        if res != QRhi.FrameOpResult.FrameOpSuccess:
            return
        try:
            now = time.perf_counter()
            if now - self._last > 0.5:                   # resumed after a pause: fresh fps count
                self._fps_n, self._fps_t, self._cpu_acc = 0, now, 0.0
            dt = min(0.1, max(1e-4, now - self._last)) if self._last else 1.0 / 60
            self._last = now
            self.state.pull()
            look, fade, epoch = self.page.look_state(now)
            title = self.state.title_alpha(now) if (self.fullscreen and self.page.titles_wanted()) else 0.0
            self.pipe.draw(sc.currentFrameCommandBuffer(), sc.currentFrameRenderTarget(), self.p2, now, dt, look,
                           fade, epoch, self.hdr, self.white, self.peak, title, wall=self.page.wall_state(now),
                           gaming=self.gaming.active)
            if self.fullscreen and (self._gaming_attempted or not self._gaming_display):
                self.last_output = "HDR10+ Gaming" if self.gaming.active else ("HDR" if self.hdr else "SDR")
            self._cpu_acc = getattr(self, "_cpu_acc", 0.0) + (time.perf_counter() - t_cpu)
        finally:
            t_e = time.perf_counter()
            r.endFrame(sc)                               # a begun frame is always ended, or the next can't begin
        if self.profile is not None:
            self.profile.append((t_a, (t_b - t_a) * 1e3, (t_c - t_b) * 1e3, (t_d - t_c) * 1e3,
                                 (time.perf_counter() - t_e) * 1e3, (t_e - t_cpu) * 1e3))
        self._fps_n += 1
        if now - self._fps_t >= 1.0:
            self.fps = self._fps_n / (now - self._fps_t)
            self.cpu_ms = self._cpu_acc / self._fps_n * 1000.0
            self._fps_n, self._fps_t, self._cpu_acc = 0, now, 0.0

    # ------------------------------------------------------------------ events
    def event(self, e):
        if e.type() == QEvent.Type.UpdateRequest:
            self.render()
            return True
        return super().event(e)

    def exposeEvent(self, e):
        if self.isExposed():
            if self.rhi is None and not self.error:
                if not self._init():
                    return
            self.render()
        else:
            self._suspend_gaming()

    def resizeEvent(self, e):
        if self.rhi is not None and self.isExposed():
            self.requestUpdate()

    def mouseDoubleClickEvent(self, e):
        self.toggle_fullscreen.emit()

    def mouseMoveEvent(self, e):
        if self.fullscreen:
            self.unsetCursor()
            self._cursor_timer.start(1500)

    def keyPressEvent(self, e):
        k = e.key()
        g = self.state.game
        if g is not None and g.on and g.mode == "band" and k in BAND_KEYS:
            if not e.isAutoRepeat():
                g.press(BAND_KEYS[k], 1.0, time.perf_counter(), player=1)
        elif g is not None and g.on and k in GAME_KEYS:
            if not e.isAutoRepeat():
                g.press(GAME_KEYS[k], 1.0, time.perf_counter())
        elif g is not None and g.on and k == Qt.Key.Key_Space:
            g.fire(0)
        elif k == Qt.Key.Key_G:
            self.page.toggle_game()
        elif k == Qt.Key.Key_Escape:
            self.leave_fullscreen.emit()
        elif k in (Qt.Key.Key_F11, Qt.Key.Key_F, Qt.Key.Key_Return, Qt.Key.Key_Enter):
            self.toggle_fullscreen.emit()
        elif k in (Qt.Key.Key_Right, Qt.Key.Key_Space, Qt.Key.Key_Down):
            self.step_look.emit(1)
        elif k in (Qt.Key.Key_Left, Qt.Key.Key_Up):
            self.step_look.emit(-1)
        elif Qt.Key.Key_1 <= k <= Qt.Key.Key_9:
            self.step_look.emit(100 + k - Qt.Key.Key_1)
        elif k == Qt.Key.Key_0:
            self.step_look.emit(109)
        elif k in LOOK_SHORTCUTS:
            self.step_look.emit(100 + LOOK_KEYS.index(LOOK_SHORTCUTS[k]))
        elif k == Qt.Key.Key_A:
            self.page.set_auto(not self.page.auto_wanted())
        elif k == Qt.Key.Key_M:
            if not e.isAutoRepeat():
                self.page.toggle_song_map()
        elif k == Qt.Key.Key_W:
            self.page.step_wall()
        else:
            super().keyPressEvent(e)

    def keyReleaseEvent(self, e):
        g = self.state.game
        if g is not None and g.on and g.mode == "band" and e.key() in BAND_KEYS and not e.isAutoRepeat():
            g.release(BAND_KEYS[e.key()], time.perf_counter(), player=1)
        elif g is not None and g.on and e.key() in GAME_KEYS and not e.isAutoRepeat():
            g.release(GAME_KEYS[e.key()], time.perf_counter())
        else:
            super().keyReleaseEvent(e)

    def closeEvent(self, e):
        if self.fullscreen:
            self.leave_fullscreen.emit()
        super().closeEvent(e)
