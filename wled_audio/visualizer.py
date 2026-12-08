"""GPU visualizer: the LED strip's light, big. Rendered with Qt's QRhi on Direct3D 11.

Every colour comes from what the strip shows (the current LED frame, a few seconds of
LED history) and the show's palette; the audio features only drive motion and punch.

* VisState    – the engine's frames, taken in order at each displayed frame, plus the palette
                and brightness from the UI tick (main thread); shared by all windows.
* VisWindow   – a native QWindow with its own D3D11 swapchain. HDR displays get an scRGB
                (FP16) swapchain so lamps and flashes shine above SDR white; SDR displays get
                tone-mapped, dithered 8-bit. It renders at the display's refresh rate (vsync)
                and only while it is exposed.
* The page around it (looks, display picker, HDR switch, fullscreen) is qml/VisualizerPage.qml,
  driven by vis_controller.VisController.

* Pipeline    – the GPU passes, shared by the windows and tools/render_vis.py.

Per frame: a soft light buffer at reduced resolution (with feedback for haze, trails and
the liquid warp), a full-resolution composite with the crisp parts of each look (linear
HDR light), a five-level bloom chain of that picture, and a final pass that adds the glow,
moves the camera with the song (push-in on a build-up, shock ring on a drop), draws the
song title and tone-maps. A native window is used instead of QOpenGLWidget because GL
widgets make the whole Mica window black, and the widget backing store can't show HDR anyway.

The visualizer knows the song like the lights do: the part (verse, chorus, build-up, drop),
how big this chorus is (the arc), snares, hi-hats, downbeats, the stereo balance, the
palette's key / fill / accent colours and the audio waveform all reach the shaders.
"""
from __future__ import annotations

import ctypes
import os
import time
import traceback
from collections import deque
from ctypes import wintypes

import numpy as np
from PySide6.QtCore import QEvent, QPoint, QSize, Qt, QTimer, Signal
from PySide6.QtGui import (QColor, QCursor, QFont, QFontMetrics, QGuiApplication, QImage, QPainter, QRhi, QRhiBuffer, QRhiColorAttachment,
                           QRhiD3D11InitParams, QRhiDepthStencilClearValue, QRhiSampler,
                           QRhiShaderResourceBinding, QRhiShaderStage,
                           QRhiSwapChain, QRhiTexture, QRhiTextureRenderTargetDescription,
                           QRhiTextureSubresourceUploadDescription, QRhiTextureUploadDescription,
                           QRhiTextureUploadEntry, QRhiVertexInputLayout, QRhiViewport, QShader, QSurface, QWindow)

from .game_view import GAME_SIZE, GameView

SHADER_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "shaders")
# a frame that fails is written here (the app has no console), and the picture carries on
ERROR_LOG = os.path.join(os.environ.get("APPDATA", os.path.expanduser("~")), "WLEDAudio", "visualizer.log")
LOOKS = (("stage", "Stage haze"), ("wall", "Light wall"), ("tunnel", "Tunnel"), ("liquid", "Liquid"),
         ("curtain", "Curtain"), ("floor", "Light floor"), ("eq", "LED EQ"), ("hive", "Hive"),
         ("scope", "Scope"), ("burst", "Sparks"))
LOOK_KEYS = [k for k, _ in LOOKS]
# what the light wall plays: the strip's own history (the original), or a pattern of its own
WALLS = (("history", "Strip history"), ("blocks", "Blocks"), ("rings", "Rings"), ("chevron", "Chevrons"),
         ("spectrum", "Spectrum"), ("checker", "Checker"), ("scanner", "Scanner"), ("rain", "Rain"),
         ("mirrorball", "Mirror ball"), ("plasma", "Plasma"), ("diamonds", "Diamonds"), ("chase", "Chase"),
         ("pinwheel", "Pinwheel"), ("ribbons", "Ribbons"), ("pops", "Pops"), ("shutters", "Shutters"),
         ("warp", "Warp"))
WALL_KEYS = [k for k, _ in WALLS]
CALM_LOOKS = ["stage", "liquid", "curtain", "floor", "scope"]     # Auto: looks that suit a quiet song
LIGHT_MAX = 1280          # long side of the soft light buffer (it is blurry by nature)
UBUF_SIZE = 37 * 16       # see shaders/base.glsl
BLOOM_LEVELS = 5
TITLE_SIZE = (1024, 160)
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
        if not u.GetMonitorInfoW(hmon, ctypes.byref(mi)):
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
        self.hist[..., 3] = 255
        self.rows = 0                         # history rows written so far
        self.version = 0
        self.n = 60
        self.has_top = False
        self.t0 = time.perf_counter()
        self._hist_t: float | None = None
        self.kick_t = self.beat_t = self.drop_t = self.onset_t = -1e9
        self.snare_t = self.hat_t = self.down_t = self.part_t = self.song_t = -1e9
        self.kick_ts, self.kick_seeds = [-1e9] * 4, [0.0] * 4      # the last four kicks / snares
        self.snare_ts, self.snare_seeds = [-1e9] * 4, [0.0] * 4
        self._beat_count = None
        self.bpm = 120.0
        self.phase = 0.0
        self.phase_t = self.t0
        self._beats = 0                       # whole beats so far: with the phase, a beat position that never jumps back
        self._bar0 = 0                        # the beat count of a bar's first beat (mod 4)
        self._bars = 0                        # bars so far, counted on the song's own bar lines (a bar is not always four beats)
        self._bar_pos = 0.0                   # the beat position of the last bar line
        self._bar_len = 4                     # beats in a bar
        self._down_pos = 0.0                  # the beat position of the last bar line that was heard
        self._bar_ns: list = []               # the last few bars' lengths
        # a learned song knows what comes: seconds left in this part, its length, the next part and its length
        self.part_left = self.part_len = self.next_len = -1.0
        self.next_role = ""
        self.peaks = np.zeros(24, np.float32) # the bands' peaks: up at once, down slowly
        self.live = self.live_to = 0.0        # music is playing (smoothed)
        self.audio = np.zeros(4, np.float32)
        self.bands = np.zeros(24, np.float32)
        self.avg = np.zeros(4, np.float32)
        self.hit = 0.0
        self.intensity = 0.5
        self.fed = 0.0
        self.source = deque()                 # the engine's frame queue (Engine.vis_frames)
        self.game = None                      # the pad game (Engine.game), drawn over the picture while it is on
        # the song, as the director sees it
        self.role = ""
        self.level = self.level_to = 0.55     # how big this part is (smoothed for the picture)
        self.build = self.build_to = 0.0      # build-up progress
        self.lift = 0.5
        self.drop_in = -1.0
        self.pan = 0.0
        self.seed = 0                         # the song's theme seed: each song gets its own variations
        self.title, self.scene = "", ""
        self.title_ver = 0
        self.calm = False
        self.song_id = self.parts = self.peak_parts = self.drops = 0     # counters the Auto look follows
        self.roles = np.full((3, 3), 0.2, np.float32)               # key / fill / accent, linear
        self.flow = np.zeros(2, np.float32)   # which way the light moves on the left / right half
        self._cent = [None, None]
        self._wave_peak = 0.05
        self._tscale = 1.0
        self._rng = np.random.default_rng()

    @staticmethod
    def _fit(frame: np.ndarray, w: int) -> np.ndarray:
        n = len(frame)
        if n <= w:
            return frame
        x = np.linspace(0, n - 1, w)
        return np.stack([np.interp(x, np.arange(n), frame[:, c]) for c in range(3)], axis=1)

    def set_style(self, lut, brightness: float = 1.0):
        """The palette (UI tick). The frames already come without the brightness slider."""
        if lut is not None and len(lut) == 256:
            self.data[2, :, :3] = np.clip(np.asarray(lut) * 255.0, 0, 255).astype(np.uint8)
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
        # one history row per engine frame (the engine runs at RATE frames per second)
        self.hist[self.rows % self.H, :, :3] = self.data[0, :, :3]
        self.rows += 1
        self._hist_t = t
        self.version += 1
        # events become timestamps, so envelopes stay smooth at any frame rate
        if f.kick:
            self.kick_t = t
            self.kick_ts = [t] + self.kick_ts[:3]
            self.kick_seeds = [float(self._rng.random() * 50.0)] + self.kick_seeds[:3]
        if f.snare:
            self.snare_t = t
            self.snare_ts = [t] + self.snare_ts[:3]
            self.snare_seeds = [float(self._rng.random() * 50.0)] + self.snare_seeds[:3]
        if f.hihat:
            self.hat_t = t
        if f.downbeat:
            self.down_t = t
        if f.onset:
            self.onset_t = t
        if f.drop:
            self.drop_t = t
            self.drops += 1
        if self._beat_count is not None and f.beat_count != self._beat_count:
            self.beat_t = t
        self._beat_count = f.beat_count
        self.bpm = float(f.bpm) if f.bpm > 0 else 120.0
        self._tscale = float(np.clip(60.0 / max(40.0, self.bpm) / 0.5, 0.6, 1.6)) if f.beat_conf >= 0.2 else 1.0
        ph = float(f.beat_phase)
        if ph < self.phase - 0.5:                        # the phase wrapped: the next beat
            self._beats += 1
        elif ph > self.phase + 0.5:                      # ... or stepped back over the line
            self._beats -= 1
        if 0.25 < ph < 0.75:                             # mid-beat the engine's own count and bar position are settled
            self._beats = int(f.beat_count)
            self._bar0 = (self._beats - int(getattr(f, "bar_beat", 0))) % 4
        self.phase, self.phase_t = ph, t
        pos = self._beats + ph
        if f.downbeat:
            n = int(round(pos - self._down_pos))
            self._down_pos = pos
            if 2 <= n <= 12:                                  # a bar is as long as most of the last few were
                self._bar_ns = (self._bar_ns + [n])[-5:]
                self._bar_len = int(sorted(self._bar_ns)[len(self._bar_ns) // 2])
            if pos - self._bar_pos > 1.5:
                self._bars += 1
            self._bar_pos = float(round(pos))
        elif pos - self._bar_pos >= self._bar_len + 1.5:      # no bar line heard: count on
            self._bars += 1
            self._bar_pos += self._bar_len
        elif pos < self._bar_pos - 1.0:                       # the beat count started over
            self._bar_pos = float(np.floor(pos))
        self.part_left, self.part_len = float(getattr(f, 'part_left', -1.0)), float(getattr(f, 'part_len', -1.0))
        self.next_role, self.next_len = str(getattr(f, 'next_role', '')), float(getattr(f, 'next_len', -1.0))
        self.audio[:] = (f.bass, f.mid, f.treble, f.volume)
        b = np.asarray(f.bands, np.float32)
        self.bands[:min(24, len(b))] = b[:24]
        self.peaks = np.maximum(self.bands, self.peaks - 0.7 / self.RATE)
        self.live_to = 0.0 if f.silent else 1.0
        self.intensity = float(f.intensity)
        self.hit = float(hit)
        self.pan = float(getattr(f, "pan", 0.0))
        lin = (fr[:, :3].astype(np.float32) / 255.0) ** 2.2
        self.avg[:3] = lin.mean(axis=0)
        self.avg[3] = float(lin.max()) if n else 0.0
        self._flow(fr, n)
        self._song(t, f, show or {})
        self.fed = t

    def _flow(self, fr: np.ndarray, n: int):
        """Which way the light is moving on each half of the strip (a scanner, moving heads):
        the speed of the brightness centre, smoothed. The stage beams lean with it."""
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
        self.lift = float(show.get("lift", 1)) / 2.0
        self.level_to = PART_LEVEL.get(role, 0.55) if role else 0.3 + 0.5 * self.intensity
        if f.section == "build":
            self.build_to = (f.section_age / (f.section_age + f.drop_in) if f.drop_in > 0
                             else min(1.0, f.section_age / (16 * f.beat_period)))
        else:
            self.build_to = 0.0
        self.drop_in = float(f.drop_in)
        roles = show.get("roles")
        if roles is not None:
            self.roles = np.asarray(roles, np.float32) ** 2.2
        w = show.get("wave")
        if w is not None and len(w) >= 1536:
            # start at a rising zero crossing so the trace stands still, then 4 samples per texel
            seg = w[:512]
            zc = np.flatnonzero((seg[:-1] < 0) & (seg[1:] >= 0))
            s0 = int(zc[0]) if len(zc) else 0
            x = w[s0:s0 + 1024].reshape(256, 4).mean(axis=1)
            self._wave_peak = max(float(np.abs(x).max()), self._wave_peak * 0.98, 1e-3)
            self.data[3, :, 0] = np.clip((x / self._wave_peak * 0.5 + 0.5) * 255.0, 0, 255).astype(np.uint8)
        else:
            self.data[3, :, 0] = 128

    def bar_at(self, now: float) -> float:
        """Bars so far, with the part after the point: how far into this bar."""
        return self._bars + float(np.clip((self.beat_at(now) - self._bar_pos) / self._bar_len, 0.0, 0.999))

    def beat_at(self, now: float) -> float:
        """Beats so far. It runs on between engine frames, but not far: without frames it waits."""
        return self._beats + self.phase + min(now - self.phase_t, 0.25) * self.bpm / 60.0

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
        """The song title (and the concert scene under it) as white text on transparent RGBA."""
        w, h = TITLE_SIZE
        img = QImage(w, h, QImage.Format.Format_RGBA8888)
        img.fill(QColor(0, 0, 0, 0))
        qp = QPainter(img)
        qp.setRenderHint(QPainter.RenderHint.TextAntialiasing)
        qp.setPen(QColor(255, 255, 255))
        big = QFont(QGuiApplication.font())
        big.setPixelSize(84)
        big.setWeight(QFont.Weight.DemiBold)
        qp.setFont(big)
        qp.drawText(0, 0, w, 104, int(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter),
                    QFontMetrics(big).elidedText(self.title, Qt.TextElideMode.ElideRight, w - 8))
        if self.scene:
            small = QFont(QGuiApplication.font())
            small.setPixelSize(38)
            qp.setFont(small)
            qp.setPen(QColor(255, 255, 255, 190))
            qp.drawText(2, 104, w, 52, int(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter), self.scene)
        qp.end()
        return bytes(img.constBits())[: w * h * 4]

    def uniforms(self, now, dt, size, light, look, hdr, white, peak, fb_up, fade=1.0, title=0.0, wall=0,
                 game=0.0, game_fx=None) -> bytes:
        u = np.zeros(UBUF_SIZE // 4, np.float32)
        pos = self.beat_at(now)
        whole = int(np.floor(pos))
        cur, prev, handover, kind, inten, layer, layer_amt, rich, clock, dip = wall if isinstance(wall, tuple) else (
            wall, wall, 1.0, 0, 0.3 + 0.6 * self.level, 0, 0.0, 0.3 + 0.7 * self.level, pos, 0.0)
        ph = pos - whole
        # the part's size glides; a build-up climbs and lets go at once when the drop lands
        self.level += (self.level_to - self.level) * min(1.0, dt * 3.0)
        self.build += (self.build_to - self.build) * min(1.0, dt * (6.0 if self.build_to > self.build else 14.0))
        age = lambda t: min(now - t, 99.0)
        u[0:4] = (size[0], size[1], light[0], light[1])
        u[4:8] = (now - self.t0, dt, ph, self.bpm)
        u[8:12] = (age(self.kick_t), age(self.beat_t), age(self.drop_t), age(self.onset_t))
        quiet = now - self.fed > 0.5                     # no data (page just opened, engine stalled)
        self.live += ((0.0 if quiet else self.live_to) - self.live) * min(1.0, dt * 2.5)
        u[12:16] = self.audio * (0.0 if quiet else 1.0)
        u[16:20] = (self.hit, self.intensity, self.n, 1.0 if self.has_top else 0.0)
        u[20:24] = (look, 1.0 if hdr else 0.0, white, peak)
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
        u[100:104] = (whole % 4096, (whole - self._bar0) % 4, cur, self.live)
        u[104:128] = self.peaks
        u[128:132] = (prev, handover, kind, inten)
        u[132:136] = (layer, layer_amt, 0.0, rich)
        cw = int(np.floor(clock))
        u[136:140] = (cw % 4096, clock - cw, dip, game)
        if game_fx is not None:                       # the pad game's hits and show time light the wall
            bursts, show = game_fx
            for k, (t, x, strength) in enumerate(sorted(bursts, reverse=True)[:2]):
                u[140 + 4 * k: 143 + 4 * k] = (min(now - t, 99.0), x, strength)
            u[143] = show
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
        self.prev, self.cur, self.t, self.dur = self.cur, idx, now, max(dur, 1e-3)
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
                    dip = min(1.0, max(0.0, (0.5 - to_line) / 0.12))     # the last half beat of sixteen bars: dark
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
        return (self.cur, self.prev, float(min(1.0, max(0.0, (now - self.t) / self.dur))), self.kind,
                float(self.intensity), self.layer, float(self.layer_amt), float(self.rich), float(self.clock),
                float(self.dip))


# =============================================================================== GPU passes
def _load_shader(name: str) -> QShader:
    with open(os.path.join(SHADER_DIR, name + ".qsb"), "rb") as fh:
        s = QShader.fromSerialized(fh.read())
    if not s.isValid():
        raise RuntimeError(f"bad shader {name}")
    return s


class Pipeline:
    """Everything the visualizer draws with, except the place the picture ends up (a window's
    swapchain, or a texture in tools/render_vis.py). Per frame:
    light (soft, reduced size, feedback) -> composite (full size, linear HDR) -> bloom chain
    (1/2 .. 1/32) -> final (glow, camera, title, tone map) into the target."""

    def __init__(self, rhi: QRhi, state: VisState):
        r = self.rhi = rhi
        self.state = state
        self.vs = _load_shader("fullscreen.vert")
        fs = {n: _load_shader(n + ".frag") for n in ("light", "composite", "down", "final")}
        self.fs_final = fs["final"]
        self.ubuf = r.newBuffer(QRhiBuffer.Type.Dynamic, QRhiBuffer.UsageFlag.UniformBuffer, UBUF_SIZE)
        self.ubuf.create()
        self.data_tex = r.newTexture(QRhiTexture.Format.RGBA8, QSize(VisState.W, 4))
        self.hist_tex = r.newTexture(QRhiTexture.Format.RGBA8, QSize(VisState.W, VisState.H))
        self.title_tex = r.newTexture(QRhiTexture.Format.RGBA8, QSize(*TITLE_SIZE))
        self.game_tex = r.newTexture(QRhiTexture.Format.RGBA8, QSize(*GAME_SIZE))
        self.game_view = GameView()
        self.game_a = 0.0                     # how much of the pad game shows (it fades in and out)
        for t in (self.data_tex, self.hist_tex, self.title_tex, self.game_tex):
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
        # light[0], light[1] (ping-pong feedback), the scene, then the bloom levels
        self.tex = [r.newTexture(fmt, QSize(16, 16), 1, QRhiTexture.Flag.RenderTarget)
                    for _ in range(3 + BLOOM_LEVELS)]
        for t in self.tex:
            t.create()
        self.rt = [r.newTextureRenderTarget(QRhiTextureRenderTargetDescription(QRhiColorAttachment(t)))
                   for t in self.tex]
        self.rp = self.rt[0].newCompatibleRenderPassDescriptor()
        for rt in self.rt:
            rt.setRenderPassDescriptor(self.rp)
            rt.create()
        self.light, self.scene, self.bloom = self.tex[:2], self.tex[2], self.tex[3:]
        st = QRhiShaderResourceBinding.StageFlag.FragmentStage
        B = QRhiShaderResourceBinding

        def srb(*textures):
            o = r.newShaderResourceBindings()
            o.setBindings([B.uniformBuffer(0, st, self.ubuf)] +
                          [B.sampledTexture(i + 1, st, t, smp) for i, (t, smp) in enumerate(textures)])
            o.create()
            return o
        look = lambda prev: srb((self.data_tex, self.smp), (self.hist_tex, self.hist_smp), (prev, self.smp))
        self.srb_light = [look(self.light[1 - i]) for i in range(2)]      # reads the other light buffer
        self.srb_comp = [look(self.light[i]) for i in range(2)]           # reads the one just drawn
        self.srb_down = [srb((src, self.smp)) for src in [self.scene] + self.bloom[:-1]]
        self.srb_final = srb(*[(t, self.smp) for t in [self.scene] + self.bloom + [self.title_tex, self.game_tex]])
        self.srbs = self.srb_light + self.srb_comp + self.srb_down + [self.srb_final]
        self.p_light = self._pipeline(self.rp, fs["light"], self.srb_light[0])
        self.p_comp = self._pipeline(self.rp, fs["composite"], self.srb_comp[0])
        self.p_down = self._pipeline(self.rp, fs["down"], self.srb_down[0])
        self.size = QSize()
        self.light_size = QSize()
        self.bloom_sizes = [QSize(16, 16)] * BLOOM_LEVELS
        self.clear = True                 # start the feedback from black (new buffers, new look)
        self._cur = 0
        self._ver = self._title_ver = -1
        self._hist_rows = 0
        self._epoch = None

    def _pipeline(self, rp, frag, srb):
        p = self.rhi.newGraphicsPipeline()
        p.setShaderStages([QRhiShaderStage(QRhiShaderStage.Type.Vertex, self.vs),
                           QRhiShaderStage(QRhiShaderStage.Type.Fragment, frag)])
        p.setVertexInputLayout(QRhiVertexInputLayout())
        p.setShaderResourceBindings(srb)
        p.setRenderPassDescriptor(rp)
        if not p.create():
            raise RuntimeError("pipeline")
        return p

    def final_pipeline(self, rp):
        """The final pass for one kind of target (a swapchain's or a texture's render pass)."""
        return self._pipeline(rp, self.fs_final, self.srb_final)

    def ensure(self, size: QSize):
        """Size the buffers for a w x h picture."""
        if size == self.size:
            return
        self.size = QSize(size)
        w, h = size.width(), size.height()
        k = min(1.0, LIGHT_MAX / max(w, h, 1))
        # the light buffer resizes in steps of 16 px: smooth window resizing doesn't rebuild it every frame
        lw, lh = (max(16, int(w * k + 0.5)) + 15) // 16 * 16, (max(16, int(h * k + 0.5)) + 15) // 16 * 16
        if QSize(lw, lh) != self.light_size:
            self.light_size = QSize(lw, lh)
            self.clear = True
        sizes = [self.light_size, self.light_size, self.size]
        self.bloom_sizes = [QSize(max(8, w >> (i + 1)), max(8, h >> (i + 1))) for i in range(BLOOM_LEVELS)]
        for t, sz in zip(self.tex, sizes + self.bloom_sizes):
            if t.pixelSize() != sz:
                t.setPixelSize(sz)
                t.create()
        for o in self.rt + self.srbs:
            o.create()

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
        new = st.rows - self._hist_rows
        if new <= 0:
            return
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

    def draw(self, cb, target, p_final, now: float, dt: float, look: int, fade: float = 1.0, epoch=None,
             hdr: bool = False, white: float = 1.0, peak: float = 1.0, title: float = 0.0, after=None,
             wall=0):
        """Record one frame into `target` (already sized like the last ensure()). `after` is a
        resource batch to run when the final pass ends (a readback)."""
        r = self.rhi
        size, ls = self.size, self.light_size
        if epoch != self._epoch:              # another look: its trails don't belong in this one
            self._epoch = epoch
            self.clear = True
        u = r.nextResourceUpdateBatch()
        self._upload(u, now, dt)
        u.updateDynamicBuffer(self.ubuf, 0, self.state.uniforms(
            now, dt, (size.width(), size.height()), (ls.width(), ls.height()), look, hdr, white, peak,
            r.isYUpInFramebuffer(), fade, title, wall, self.game_a,
            (self.game_view.bursts, self.game_view.show) if self.game_a > 0.0 else None))
        cur = self._cur
        self._cur ^= 1
        black = QColor(0, 0, 0, 255)
        ds = QRhiDepthStencilClearValue(1.0, 0)

        def run(rt, pipeline, srb, sz, batch=None, end=None):
            cb.beginPass(rt, black, ds, batch)
            cb.setGraphicsPipeline(pipeline)
            cb.setViewport(QRhiViewport(0, 0, sz.width(), sz.height()))
            cb.setShaderResources(srb)
            cb.draw(3)
            if end is not None:
                cb.endPass(end)
            else:
                cb.endPass()
        if self.clear:
            self.clear = False
            cb.beginPass(self.rt[1 - cur], black, ds, u)
            cb.endPass()
            u = None
        run(self.rt[cur], self.p_light, self.srb_light[cur], ls, u)
        run(self.rt[2], self.p_comp, self.srb_comp[cur], size)
        for i in range(BLOOM_LEVELS):
            run(self.rt[3 + i], self.p_down, self.srb_down[i], self.bloom_sizes[i])
        run(target, p_final, self.srb_final, size, end=after)

    def release(self):
        for name in ("p_light", "p_comp", "p_down", "srbs", "rt", "rp", "tex", "ubuf", "data_tex", "hist_tex",
                     "title_tex", "game_tex", "smp", "hist_smp"):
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
            self._cursor_timer = QTimer(self)
            self._cursor_timer.setSingleShot(True)
            self._cursor_timer.timeout.connect(lambda: self.setCursor(QCursor(Qt.CursorShape.BlankCursor)))
            self._cursor_timer.start(1500)

    # ------------------------------------------------------------------ setup
    def _mark_sc_dirty(self):
        self._sc_dirty = True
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
        self.white = self.white_nits / 80.0 if hdr_ok else 1.0
        self.peak = max(1.25, self.peak_nits / max(self.white_nits, 1.0)) if hdr_ok else 1.0
        self._sc_ok = sc.createOrResize()
        self.p2 = self.pipe.final_pipeline(self.rp2)
        self._sc_dirty = False

    def _drop_swapchain(self):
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
        t_b = time.perf_counter()
        self.pipe.ensure(size)
        r = self.rhi
        t_c = time.perf_counter()
        res = r.beginFrame(sc)
        t_d = time.perf_counter()
        if res == QRhi.FrameOpResult.FrameOpSwapChainOutOfDate:
            self._sc_ok = sc.createOrResize()
            if not self._sc_ok:
                return
            res = r.beginFrame(sc)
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
                           fade, epoch, self.hdr, self.white, self.peak, title, wall=self.page.wall_state(now))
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
        if g is not None and g.on and k in GAME_KEYS:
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
        elif k == Qt.Key.Key_A:
            self.page.set_auto(not self.page.auto_wanted())
        elif k == Qt.Key.Key_W:
            self.page.step_wall()
        else:
            super().keyPressEvent(e)

    def keyReleaseEvent(self, e):
        g = self.state.game
        if g is not None and g.on and e.key() in GAME_KEYS and not e.isAutoRepeat():
            g.release(GAME_KEYS[e.key()], time.perf_counter())
        else:
            super().keyReleaseEvent(e)

    def closeEvent(self, e):
        if self.fullscreen:
            self.leave_fullscreen.emit()
        super().closeEvent(e)
