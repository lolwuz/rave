"""Windows 11 style UI (PySide6 + Fluent widgets): Mica, Segoe UI, system accent
colour, light/dark following Windows, navigation like the Settings app.
Visuals are painted with QPainter so resizing stays smooth."""
from __future__ import annotations

import sys
import time

import numpy as np
from PySide6.QtCore import QPointF, QRectF, Qt, QTimer
from PySide6.QtGui import (QColor, QFont, QImage, QLinearGradient, QPainter, QPainterPath, QPen, QPixmap,
                           QRadialGradient)
from PySide6.QtGui import QAction, QActionGroup, QDesktopServices
from PySide6.QtCore import QUrl
from PySide6.QtWidgets import QApplication, QHBoxLayout, QMenu, QSizePolicy, QSystemTrayIcon, QVBoxLayout, QWidget
from qfluentwidgets import (BodyLabel, CaptionLabel, CheckBox, ComboBox, ExpandLayout, FluentIcon, FluentWindow, InfoBar,
                            InfoBarPosition, LineEdit, MessageBox, MessageBoxBase, NavigationItemPosition,
                            PasswordLineEdit, PrimaryPushButton,
                            ProgressBar, PushButton, ScrollArea, SegmentedWidget, SettingCard, SettingCardGroup,
                            SimpleCardWidget, Slider, StrongBodyLabel, SubtitleLabel, SwitchButton, Theme,
                            TitleLabel, ToolButton, isDarkTheme, setTheme, setThemeColor, themeColor)

from . import __version__
from .audio import AudioCapture
from .effects import EFFECTS
from .engine import Engine, load_settings, save_settings
from .genre import GENRE_NAMES, GENRES, MODEL_SIZE_MB
from .fonts import heading, load_fonts, numbers
from .icons import StatusPill, app_icon, icon_pixmap
from .palettes import PALETTES, label as palette_label
from .songmap import SongMap, fmt_time
from .theme import ROLE_NAMES
from .visualizer import VisualizerPage
from .game_page import GamePanel
from .layout_editor import StripLayout
from .controller_page import ControllerPanel

SECTION_TXT = {"quiet": "Silence", "normal": "Groove", "breakdown": "Breakdown", "build": "Build-up", "drop": "Drop"}
# small coloured status dots for rich-text labels (online / offline / connecting)
DOT_ON = '<span style="color:#3fb950">&#9679;</span>&nbsp; '
DOT_OFF = '<span style="color:#f85149">&#9679;</span>&nbsp; '
DOT_WAIT = '<span style="color:#8b8b8b">&#9679;</span>&nbsp; '
SILENCE_OPTS = {"Hand back to WLED": "handback", "Dim idle glow": "idle", "Fade to black": "off"}
MODE_HINTS = {"auto": "Recognises the song and runs its own show: colours, effects and cues per song part.",
              "genre": "You pick the style; the show still follows each song.",
              "effect": "One effect all the time; colours automatic or fixed."}


def icon(name: str):
    return getattr(FluentIcon, name, FluentIcon.SETTING)


def accent_color() -> QColor:
    """The Windows accent colour (Settings > Personalisation > Colours)."""
    try:
        import winreg
        with winreg.OpenKey(winreg.HKEY_CURRENT_USER, r"Software\Microsoft\Windows\DWM") as k:
            v, _ = winreg.QueryValueEx(k, "AccentColor")       # 0xAABBGGRR
        return QColor(v & 0xFF, (v >> 8) & 0xFF, (v >> 16) & 0xFF)
    except Exception:
        return QColor("#0078d4")


def set_text_card(card, text: str):
    if card.contentLabel.text() != text:
        card.setContent(text)


def set_text(label, text: str):
    if label.text() != text:
        label.setText(text)


# =============================================================================== painted views
class LedStrip(QWidget):
    """The strip is rendered as one RGBA image with numpy (LED cores plus a soft
    glow) and drawn with a single scaled blit, which is cheap even at high DPI."""
    CW, CH = 24, 40          # cell size of one LED in the source image

    def __init__(self, parent=None):
        super().__init__(parent)
        self.frame = np.zeros((60, 3), np.uint8)
        self.setMinimumHeight(46)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
        cw, ch = self.CW, self.CH
        y, x = np.mgrid[0:ch, 0:3 * cw].astype(np.float32)
        d = np.hypot(x - 1.5 * cw + 0.5, y - ch / 2 + 0.5)
        rc = cw * 0.3
        self.core = np.clip(rc + 0.8 - d, 0, 1)                  # anti-aliased disc
        self.hot = np.clip(rc * 0.4 + 0.8 - d, 0, 1) * 0.35      # white-hot centre of a lit LED
        self.glow = np.exp(-0.5 * (d / (cw * 0.5)) ** 2) * 0.3
        # light spilling sideways into the frosted channel: a vertical profile and a
        # horizontal blur kernel, applied to the LED colours in _render
        yy = np.arange(ch, dtype=np.float32) - ch / 2 + 0.5
        self.vprof = np.exp(-0.5 * (yy / (ch * 0.26)) ** 2).astype(np.float32) * 0.16
        kx = np.arange(-3 * cw, 3 * cw + 1, dtype=np.float32)
        self.kern = np.exp(-0.5 * (kx / (1.1 * cw)) ** 2)
        self.kern /= self.kern.sum() / cw * 1.0
        self.kern = self.kern.astype(np.float32)
        self._img = None

    def set_frame(self, frame, top=None):
        self.frame = frame
        rows = 2 if top is not None else 1
        if rows != getattr(self, "_rows", 1):
            self._rows = rows
            self.setFixedHeight(46 * rows + (6 if rows > 1 else 0))
        self.top = top
        self.update()

    def _render(self, frame=None) -> QImage:
        if frame is not None:
            saved, self.frame = self.frame, frame
            try:
                return self._render()
            finally:
                self.frame = saved
        n = len(self.frame)
        cw, ch = self.CW, self.CH
        W = (n + 2) * cw
        rgb = np.zeros((ch, W, 3), np.float32)
        a = np.zeros((ch, W), np.float32)
        col = self.frame.astype(np.float32) / 255.0
        lum = col.max(axis=1)
        off_rgb = 1.0 if isDarkTheme() else 0.0
        off_a = 0.09 if isDarkTheme() else 0.11
        # diffuse spill: LED colours as pixel columns, blurred along the strip
        cols = np.zeros((W, 3), np.float32)
        lit = np.where(lum[:, None] > 0.03, col, 0)
        cols[cw + cw // 2: cw + cw // 2 + n * cw: cw] = lit
        spill = np.stack([np.convolve(cols[:, c], self.kern, mode="same") for c in range(3)], axis=1)
        spill = np.clip(spill, 0, 1) * self.vprof[:, None, None]
        rgb += spill
        a += spill.max(axis=2)
        for i in range(n):
            sl = slice(i * cw, i * cw + 3 * cw)
            if lum[i] > 0.03:
                g = self.glow * lum[i]
                rgb[:, sl] += (self.core + g)[..., None] * col[i] + (self.hot * lum[i])[..., None]
                a[:, sl] += self.core + g
            else:
                rgb[:, sl] += (self.core * off_a * off_rgb)[..., None]
                a[:, sl] += self.core * off_a
        a = np.clip(a, 0, 1)
        rgb = np.minimum(rgb, a[..., None])                      # premultiplied
        buf = np.empty((ch, W, 4), np.uint8)
        buf[..., :3] = (rgb * 255).astype(np.uint8)
        buf[..., 3] = (a * 255).astype(np.uint8)
        self._buf = np.ascontiguousarray(buf)                    # keep alive for QImage
        return QImage(self._buf.data, W, ch, W * 4, QImage.Format_RGBA8888_Premultiplied)

    CH_PAD = 0.45      # channel end cap beyond the first / last LED's cell, in LED cells

    def _scale(self, n: int, w: float, h: float) -> float:
        """Fits the whole channel (end caps included) in w x h."""
        return min((w - 2) / ((n + 2 * self.CH_PAD) * self.CW), h / self.CH * 1.15)

    def _draw_strip(self, p: QPainter, img: QImage, n: int, cx: float, y0: float, scale: float):
        """One strip inside its frosted diffuser channel, centred on cx. The LED light is
        clipped to the channel, and the border is drawn last so it stays crisp on top."""
        dark = isDarkTheme()
        cell = self.CW * scale
        tw, th = img.width() * scale, img.height() * scale
        ch_h = th * 0.78
        ch_w = (n + 2 * self.CH_PAD) * cell
        r = QRectF(cx - ch_w / 2, y0 + (th - ch_h) / 2, ch_w, ch_h)
        x0 = cx - n * cell / 2 - cell                          # the image has one spare cell each side
        rad = r.height() / 2
        path = QPainterPath()
        path.addRoundedRect(r, rad, rad)
        p.setRenderHint(QPainter.Antialiasing)
        p.fillPath(path, QColor(0, 0, 0, 60) if dark else QColor(0, 0, 0, 10))
        p.save()
        p.setClipPath(path)
        p.drawImage(QRectF(x0, y0, tw, th), img)
        p.restore()
        edge = QLinearGradient(0, r.top(), 0, r.bottom())
        edge.setColorAt(0, QColor(0, 0, 0, 40) if dark else QColor(0, 0, 0, 22))
        edge.setColorAt(1, QColor(255, 255, 255, 24) if dark else QColor(255, 255, 255, 220))
        p.setPen(QPen(edge, 1))
        p.setBrush(Qt.NoBrush)
        p.drawPath(path)

    def paintEvent(self, e):
        p = QPainter(self)
        p.setRenderHint(QPainter.SmoothPixmapTransform)
        w, h = self.width(), self.height()
        top = getattr(self, "top", None)
        if top is not None:                    # two strips: the truss row above the floor row
            rh = (h - 6) / 2
            for row, fr in enumerate((top, self.frame)):
                img = self._render(fr)
                n = len(fr)
                scale = self._scale(n, w, rh)
                y0 = row * (rh + 6) + (rh - img.height() * scale) / 2
                self._draw_strip(p, img, n, w / 2, y0, scale)
            return
        img = self._render()
        n = len(self.frame)
        scale = self._scale(n, w, h)
        self._draw_strip(p, img, n, w / 2, (h - img.height() * scale) / 2, scale)


class Spectrum(QWidget):
    """Frequency bands as glass bars: full colour at the top fading towards the
    base, a slowly falling peak cap per band, and two soft beat / kick lamps."""
    RIGHT = 54

    def __init__(self, parent=None):
        super().__init__(parent)
        self.bands = np.zeros(24)
        self.peaks = np.zeros(24)
        self.colors = [QColor(themeColor())] * 24
        self.beat = self.kick = 0.0
        self._bg = None
        self._bg_key = None
        self._font = QFont("Segoe UI Variable Small", 8)
        self.setMinimumHeight(150)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)

    def set_data(self, bands, colors, beat: bool, kick: bool):
        self.bands = bands
        b = np.asarray(bands, np.float64)
        if self.peaks.shape != b.shape:
            self.peaks = b.copy()
        self.peaks = np.maximum(b, self.peaks - 0.008)
        self.colors = colors
        self.beat = 1.0 if beat else self.beat * 0.82
        self.kick = 1.0 if kick else self.kick * 0.82
        self.update()

    def paintEvent(self, e):
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        p.setPen(Qt.NoPen)
        w, h = self.width(), self.height()
        dark = isDarkTheme()
        nb = len(self.bands)
        right = self.RIGHT
        bw = (w - right) / nb
        gap = max(3.0, bw * 0.3)
        top, base = 6.0, h - 6.0
        span = base - top
        key = (w, h, nb, dark, self.devicePixelRatioF())
        if self._bg_key != key:          # static background (guides + labels) drawn once per size
            dpr = self.devicePixelRatioF()
            self._bg = QPixmap(int(w * dpr), int(h * dpr))
            self._bg.setDevicePixelRatio(dpr)
            self._bg.fill(Qt.transparent)
            bp = QPainter(self._bg)
            bp.setRenderHint(QPainter.Antialiasing)
            bp.setPen(Qt.NoPen)
            ink = (lambda a: QColor(255, 255, 255, a)) if dark else (lambda a: QColor(0, 0, 0, a))
            for k in (0.25, 0.5, 0.75):                     # faint level guides
                bp.setBrush(ink(9))
                bp.drawRect(QRectF(0, base - span * k, w - right - gap / 2, 1))
            bp.setBrush(ink(26))                            # baseline
            bp.drawRoundedRect(QRectF(0, base, w - right - gap / 2, 1.5), 0.75, 0.75)
            bp.setFont(self._font)
            bp.setPen(ink(120))
            for k, label in enumerate(("beat", "kick")):
                bp.drawText(QRectF(w - right / 2 - 22, 28 + k * 46, 44, 14), Qt.AlignCenter, label)
            bp.end()
            self._bg_key = key
        p.drawPixmap(0, 0, self._bg)
        rad = min(4.0, (bw - gap) / 2)
        for i, v in enumerate(self.bands):
            v = float(v)
            x = i * bw + gap / 2
            bh = max(2.0, v * span)
            c = QColor(self.colors[i])
            g = QLinearGradient(0, base - bh, 0, base)
            c.setAlpha(int(120 + 120 * v))
            g.setColorAt(0, c)
            c2 = QColor(c)
            c2.setAlpha(12 if dark else 26)
            g.setColorAt(1, c2)
            p.setBrush(g)
            p.drawRoundedRect(QRectF(x, base - bh, bw - gap, bh), rad, rad)
            pk = float(self.peaks[i])
            if pk > 0.03:                                    # falling peak cap
                cap = QColor(self.colors[i]).lighter(125)
                cap.setAlpha(210)
                p.setBrush(cap)
                p.drawRoundedRect(QRectF(x, base - pk * span - 4, bw - gap, 2), 1, 1)
        # beat / kick lamps: soft glowing orbs
        for k, (val, base_c) in enumerate(((self.beat, themeColor()), (self.kick, QColor("#ff8a3d")))):
            cx, cy = w - right / 2, 16 + k * 46
            if val > 0.05:
                halo = QRadialGradient(QPointF(cx, cy), 16)
                hc = QColor(base_c)
                hc.setAlpha(int(110 * val))
                halo.setColorAt(0, hc)
                hc.setAlpha(0)
                halo.setColorAt(1, hc)
                p.setBrush(halo)
                p.drawEllipse(QPointF(cx, cy), 16, 16)
            c = QColor(base_c)
            c.setAlpha(int(60 + 195 * val))
            p.setBrush(c if val > 0.05 else (QColor(255, 255, 255, 26) if dark else QColor(0, 0, 0, 22)))
            p.drawEllipse(QPointF(cx, cy), 6.5, 6.5)


class PaletteBar(QWidget):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.lut = np.zeros((256, 3), np.float32)
        self.setFixedHeight(8)

    def set_lut(self, lut):
        if not np.array_equal(lut, self.lut):
            self.lut = lut.copy()
            self.update()

    def paintEvent(self, e):
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        g = QLinearGradient(0, 0, self.width(), 0)
        for i in range(0, 256, 16):
            c = self.lut[i] * 255
            g.setColorAt(i / 255, QColor(int(c[0]), int(c[1]), int(c[2])))
        c = self.lut[255] * 255
        g.setColorAt(1, QColor(int(c[0]), int(c[1]), int(c[2])))
        r = QRectF(0.5, 0.5, self.width() - 1, self.height() - 1)
        path = QPainterPath()
        path.addRoundedRect(r, r.height() / 2, r.height() / 2)
        p.fillPath(path, g)
        p.setPen(QPen(QColor(255, 255, 255, 50), 1))
        p.setBrush(Qt.NoBrush)
        p.drawPath(path)


class MiniBar(QWidget):
    """Light-weight Fluent-looking progress bar (cheap to lay out and paint)."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.v = 0.0
        self.setFixedHeight(6)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)

    def set_value(self, v: float):
        v = max(0.0, min(1.0, float(v)))
        if abs(v - self.v) > 0.004:
            self.v = v
            self.update()

    def set_muted(self, muted: bool):
        """Muted bars (runners-up) are drawn grey, so the leading value stands out."""
        if muted != getattr(self, "muted", False):
            self.muted = muted
            self.update()

    def paintEvent(self, e):
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        p.setPen(Qt.NoPen)
        w, h = self.width(), self.height()
        dark = isDarkTheme()
        p.setBrush(QColor(255, 255, 255, 22) if dark else QColor(0, 0, 0, 22))
        p.drawRoundedRect(QRectF(0, h / 2 - 1, w, 2), 1, 1)
        if self.v > 0:
            if getattr(self, "muted", False):
                p.setBrush(QColor(255, 255, 255, 80) if dark else QColor(0, 0, 0, 70))
            else:
                g = QLinearGradient(0, 0, max(h, w * self.v), 0)
                c = QColor(themeColor())
                g.setColorAt(1, c)
                c = QColor(c)
                c.setAlpha(150)
                g.setColorAt(0, c)
                p.setBrush(g)
            p.drawRoundedRect(QRectF(0, 0, max(h, w * self.v), h), h / 2, h / 2)


class BandPreview(QWidget):
    """What the screen capture sees: the sampled bottom band, the LED zones
    over it, and the resulting LED colours underneath."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.band = None
        self.leds = None
        self.h0, self.h1, self.rev = 0.0, 1.0, False
        self.setMinimumHeight(96)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)

    def set_data(self, band, leds, h0, h1, rev):
        self.band, self.leds, self.h0, self.h1, self.rev = band, leds, h0, h1, rev
        self.update()

    def paintEvent(self, e):
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        w, h = self.width(), self.height()
        bh = h * 0.55
        frame = QColor(255, 255, 255, 40) if isDarkTheme() else QColor(0, 0, 0, 40)
        path = QPainterPath()
        path.addRoundedRect(QRectF(0, 0, w, bh), 6, 6)
        if self.band is not None and len(self.band):
            b = (np.clip(self.band, 0, 1) * 255).astype(np.uint8)
            img = np.ascontiguousarray(np.repeat(b[None, :, :], 2, axis=0))
            self._img_buf = img
            q = QImage(img.data, img.shape[1], 2, img.shape[1] * 3, QImage.Format_RGB888)
            p.save()
            p.setClipPath(path)
            p.setRenderHint(QPainter.SmoothPixmapTransform)
            p.drawImage(QRectF(0, 0, w, bh), q)
            # dim the parts of the screen the strip does not cover
            p.fillRect(QRectF(0, 0, w * self.h0, bh), QColor(0, 0, 0, 150))
            p.fillRect(QRectF(w * self.h1, 0, w * (1 - self.h1), bh), QColor(0, 0, 0, 150))
            p.restore()
        p.setPen(frame)
        p.setBrush(Qt.NoBrush)
        p.drawPath(path)
        if self.leds is not None and len(self.leds):
            n = len(self.leds)
            x0, x1 = w * self.h0, w * self.h1
            zw = (x1 - x0) / n
            p.setPen(QColor(255, 255, 255, 50))
            for i in range(1, n):
                x = x0 + i * zw
                p.drawLine(QPointF(x, bh - 8), QPointF(x, bh))
            p.setPen(Qt.NoPen)
            leds = self.leds[::-1] if self.rev else self.leds
            for i, c in enumerate(leds):
                c = np.clip(c, 0, 1) * 255
                p.setBrush(QColor(int(c[0]), int(c[1]), int(c[2])))
                p.drawRoundedRect(QRectF(x0 + i * zw + 1, bh + 10, max(1.0, zw - 2), h - bh - 12), 3, 3)


class Badge(QWidget):
    """Header tile: the current palette as a soft glass gradient, with one
    monochrome icon on top (genre, listening, screen...)."""
    S = 60

    def __init__(self, parent=None):
        super().__init__(parent)
        self.icon, self.lut = "none", None
        self.setFixedSize(self.S, self.S)

    def set_state(self, icon_name: str, lut=None):
        """lut None: neutral tile (silence)."""
        if lut is not None:
            lut = lut[::32].copy()
        same_lut = (lut is None and self.lut is None) or (
            lut is not None and self.lut is not None and np.allclose(lut, self.lut, atol=0.01))
        if icon_name != self.icon or not same_lut:
            self.icon, self.lut = icon_name, lut
            self.update()

    def paintEvent(self, e):
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        dark = isDarkTheme()
        S = self.S
        r = QRectF(0.5, 0.5, S - 1, S - 1)
        path = QPainterPath()
        path.addRoundedRect(r, 15, 15)
        if self.lut is not None:
            g = QLinearGradient(0, 0, S, S)
            n = len(self.lut)
            for i, c in enumerate(self.lut):
                c = np.clip(c * 0.85 + 0.08, 0, 1) * 255
                g.setColorAt(i / max(1, n - 1), QColor(int(c[0]), int(c[1]), int(c[2])))
            p.fillPath(path, g)
            p.fillPath(path, QColor(0, 0, 0, 70))                 # keeps the white icon readable
            ink = QColor(255, 255, 255, 240)
        else:
            p.fillPath(path, QColor(255, 255, 255, 16) if dark else QColor(0, 0, 0, 10))
            ink = QColor(255, 255, 255, 150) if dark else QColor(0, 0, 0, 120)
        # glass: bright top edge fading out, hairline border
        hl = QLinearGradient(0, 0, 0, S)
        hl.setColorAt(0, QColor(255, 255, 255, 70))
        hl.setColorAt(0.5, QColor(255, 255, 255, 0))
        p.setPen(QPen(hl, 1))
        p.setBrush(Qt.NoBrush)
        p.drawPath(path)
        sz = 26
        p.drawPixmap(int((S - sz) / 2), int((S - sz) / 2), icon_pixmap(self.icon, sz, ink, self.devicePixelRatioF()))


# =============================================================================== helpers
class Card(SimpleCardWidget):
    """Frosted glass panel: a translucent fill that lets the page's colour
    backdrop through, and a hairline edge that is brighter at the top, like
    light catching the rim of a glass pane."""
    RADIUS = 14

    def __init__(self, title: str | None = None, parent=None, spacing=8):
        super().__init__(parent)
        self.box = QVBoxLayout(self)
        self.box.setContentsMargins(22, 18, 22, 18)
        self.box.setSpacing(spacing)
        if title:
            self.title = StrongBodyLabel(title, self)
            self.box.addWidget(self.title)

    def paintEvent(self, e):
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        dark = isDarkTheme()
        h = self.height()
        r = QRectF(self.rect()).adjusted(0.5, 0.5, -0.5, -0.5)
        path = QPainterPath()
        path.addRoundedRect(r, self.RADIUS, self.RADIUS)
        fill = QLinearGradient(0, 0, 0, h)
        fill.setColorAt(0, QColor(255, 255, 255, 8) if dark else QColor(255, 255, 255, 190))
        fill.setColorAt(1, QColor(255, 255, 255, 4) if dark else QColor(255, 255, 255, 150))
        p.fillPath(path, fill)
        edge = QLinearGradient(0, 0, 0, min(h, 160))
        edge.setColorAt(0, QColor(255, 255, 255, 38) if dark else QColor(255, 255, 255, 255))
        edge.setColorAt(1, QColor(255, 255, 255, 10) if dark else QColor(0, 0, 0, 14))
        p.setPen(QPen(edge, 1))
        p.setBrush(Qt.NoBrush)
        p.drawPath(path)


class Page(ScrollArea):
    def __init__(self, name: str, title: str | None, parent=None, top_align=True):
        super().__init__(parent)
        self.setObjectName(name)
        self.view = QWidget(self)
        self.view.setObjectName("view")
        # settings pages use Fluent's ExpandLayout (it follows the groups' heights);
        # the home dashboard uses a normal box layout so the spectrum can stretch
        self.vbox = QVBoxLayout(self.view) if not top_align else ExpandLayout(self.view)
        self.vbox.setContentsMargins(36, 24, 36, 32)
        self.vbox.setSpacing(18 if top_align else 14)
        self.setWidget(self.view)
        self.setWidgetResizable(True)
        self.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self.enableTransparentBackground()
        self.view.setStyleSheet("QWidget#view{background: transparent}")
        if title:
            self.vbox.addWidget(heading(TitleLabel(title, self.view)))

    def group(self, title: str) -> SettingCardGroup:
        g = SettingCardGroup(title, self.view)
        self.vbox.addWidget(g)
        return g


def card_with(icon_name, title, content, *widgets, parent=None) -> SettingCard:
    c = SettingCard(icon(icon_name), title, content, parent)
    for w in widgets:
        c.hBoxLayout.addWidget(w, 0, Qt.AlignRight)
        c.hBoxLayout.addSpacing(8)
    c.hBoxLayout.addSpacing(8)
    return c


class LightPicker(MessageBoxBase):
    """Tick the Home Assistant lights that join the show, room by room. The order here is the
    order they take along the strip, so a room's lights get neighbouring colours."""

    def __init__(self, lights: list[dict], chosen: list[str] | None, parent=None):
        super().__init__(parent)
        from .homeassistant import default_pick
        picked = set(default_pick(lights) if chosen is None else chosen)
        self.viewLayout.addWidget(heading(SubtitleLabel("Lights that join the show", self)))
        self.viewLayout.addWidget(CaptionLabel("Each light takes the colour of its own part of the strip. "
                                               "Afterwards they get back what they were doing.", self))
        area = ScrollArea(self)
        area.setWidgetResizable(True)
        area.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        area.enableTransparentBackground()
        box = QWidget(area)
        box.setObjectName("box")
        box.setStyleSheet("QWidget#box{background: transparent}")
        col = QVBoxLayout(box)
        col.setContentsMargins(0, 4, 8, 4)
        col.setSpacing(6)
        self.boxes = []
        room = None
        for x in lights:
            if x["area"] != room:
                room = x["area"]
                col.addSpacing(6)
                col.addWidget(StrongBodyLabel(room or "No room", box))
            notes = [n for n, on in (("RAVE drives it over WLED already", x["wled"]),
                                     ("group: its lights would get everything twice", x["group"]),
                                     ("brightness only", not x["color"]),
                                     ("unavailable", x["state"] == "unavailable")) if on]
            cb = CheckBox(x["name"] + (f"  ·  {', '.join(notes)}" if notes else ""), box)
            cb.setToolTip(x["entity_id"])
            cb.setChecked(x["entity_id"] in picked)
            col.addWidget(cb)
            self.boxes.append((x["entity_id"], cb))
        if not lights:
            col.addWidget(BodyLabel("Home Assistant has no lights for this token.", box))
        col.addStretch(1)
        area.setWidget(box)
        area.setMinimumHeight(min(420, 60 + 34 * len(lights)))
        self.viewLayout.addWidget(area)
        row = QHBoxLayout()
        for text, fn in (("All", lambda: True), ("None", lambda: False)):
            b = PushButton(text, self)
            b.clicked.connect(lambda *_, f=fn: [cb.setChecked(f()) for _, cb in self.boxes])
            row.addWidget(b)
        row.addStretch(1)
        self.viewLayout.addLayout(row)
        self.yesButton.setText("Use these lights")
        self.cancelButton.setText("Cancel")
        self.widget.setMinimumWidth(520)

    def chosen(self) -> list[str]:
        return [e for e, cb in self.boxes if cb.isChecked()]


# =============================================================================== window
class MainWindow(FluentWindow):
    def __init__(self):
        super().__init__()
        load_fonts()
        self.settings = load_settings()
        # RAVE starts with the screen ambient light on (keeps "Both" if that was chosen)
        self.settings["streaming"] = True
        if self.settings.get("source") != "both":
            self.settings["source"] = "screen"
        self.engine = Engine(self.settings)
        self.devices = []
        self._tick_n = 0
        self._wled_seen = set()
        self._sliders = {}               # settings key -> [(slider, scale)]: a controller knob moves them too
        self._updating = False

        self.setWindowTitle("RAVE")
        self.setWindowIcon(app_icon())
        self.resize(1240, 900)
        self.setMinimumSize(960, 660)

        self.home = Page("home", None, self, top_align=False)
        self.devices_page = Page("devices", "Devices", self)
        self.lights_page = Page("lights", "Lights", self)
        self.settings_page = Page("settings", "Settings", self)
        self.screen_page = Page("screen", "Screen", self)
        self.vis_page = VisualizerPage(self.settings, self)
        self.controller_page = Page("controller", "Controller", self, top_align=False)
        self.controller = ControllerPanel(self.engine, self.settings, Card, lambda: save_settings(self.settings),
                                          self.controller_page.view)
        self.controller_page.vbox.addWidget(self.controller)
        self.game_page = Page("game", "Pad game", self, top_align=False)
        self.game_panel = GamePanel(self.engine, self.settings, Card, lambda: save_settings(self.settings),
                                    lambda: self.switchTo(self.vis_page), self.game_page.view)
        self.game_page.vbox.addWidget(self.game_panel)
        self._build_home()
        self._build_devices()
        self._build_lights()
        self._build_settings()
        self._build_screen()

        self.addSubInterface(self.home, FluentIcon.HOME, "Now playing")
        self.addSubInterface(self.vis_page, FluentIcon.VIEW, "Visualizer")
        self.addSubInterface(self.lights_page, FluentIcon.PALETTE, "Lights")
        self.addSubInterface(self.controller_page, FluentIcon.GAME, "Controller")
        self.addSubInterface(self.game_page, FluentIcon.PLAY, "Pad game")
        self.addSubInterface(self.screen_page, FluentIcon.VIDEO, "Screen")
        self.addSubInterface(self.devices_page, FluentIcon.SPEAKERS, "Devices")
        self.addSubInterface(self.settings_page, FluentIcon.SETTING, "Settings", NavigationItemPosition.BOTTOM)
        self.navigationInterface.setExpandWidth(220)
        self._build_power()

        self._load_devices(initial=True)
        self._connect()
        # auto-adding newly found strips is paused (the new strip overheated); "Find WLEDs" on the
        # Devices page still adds strips by hand
        # if not self.settings.get("strips_checked"):
        #     self._find_wleds(auto=True)
        self.vis_page.attach(self.engine.vis_frames, self.engine.game)
        self.engine.start()
        self.timer = QTimer(self)
        self.timer.timeout.connect(self._tick)
        self.timer.start(16)

    # --------------------------------------------------------------------- home
    def _build_home(self):
        v = self.home.vbox
        v.setSpacing(14)
        root = self.home.view

        # header
        head = Card(parent=root)
        row = QHBoxLayout()
        row.setSpacing(16)
        self.badge = Badge(head)
        row.addWidget(self.badge)
        col = QVBoxLayout()
        col.setSpacing(2)
        self.g_name = heading(TitleLabel("Waiting for music…", head))
        self.g_sub = CaptionLabel("", head)
        # long now-playing lines must not force the page wider than the window: elide instead
        self.g_sub.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Preferred)
        self.g_sub.setMinimumWidth(0)
        tr = QHBoxLayout()
        tr.setSpacing(8)
        tr.addWidget(self.g_name)
        tr.addSpacing(4)
        self.scene_pill = StatusPill(head)
        self.learn_pill = StatusPill(head)
        for pill in (self.scene_pill, self.learn_pill):
            tr.addWidget(pill, 0, Qt.AlignVCenter)
        tr.addStretch(1)
        col.addStretch(1)
        col.addLayout(tr)
        col.addWidget(self.g_sub)
        col.addStretch(1)
        row.addLayout(col, 1)
        rc = QVBoxLayout()
        rc.setSpacing(2)
        self.bpm_lbl = heading(TitleLabel("— BPM", head))
        self.sec_lbl = CaptionLabel("", head)
        self.bpm_lbl.setAlignment(Qt.AlignRight)
        self.sec_lbl.setAlignment(Qt.AlignRight)
        rc.addStretch(1)
        rc.addWidget(self.bpm_lbl)
        rc.addWidget(self.sec_lbl)
        rc.addStretch(1)
        row.addLayout(rc)
        head.box.addLayout(row)
        head.box.addSpacing(6)
        sep = QWidget(head)
        sep.setFixedHeight(1)
        sep.setStyleSheet("background: qlineargradient(x1:0, y1:0, x2:1, y2:0, stop:0 rgba(128,128,128,0.22), "
                          "stop:0.7 rgba(128,128,128,0.12), stop:1 rgba(128,128,128,0))")
        head.box.addWidget(sep)
        head.box.addSpacing(4)
        quick = head
        q = QHBoxLayout()
        q.setSpacing(14)
        self.q_mode = self._mode_widget(quick)
        q.addWidget(self.q_mode)
        self.q_mode.setVisible(self.settings.get("source", "music") != "screen")
        q.addStretch(1)
        q.addWidget(BodyLabel("Brightness", quick))
        self.q_bright = Slider(Qt.Horizontal, quick)
        self.q_bright.setRange(5, 100)
        self.q_bright.setFixedWidth(200)
        self.q_bright.setValue(int(self.settings["brightness"] * 100))
        self.q_bright.valueChanged.connect(lambda val: self._set_slider("brightness", val / 100))
        q.addWidget(self.q_bright)
        quick.box.addLayout(q)
        v.addWidget(head)

        # LED strip
        strip = Card("LED strip", root, spacing=4)
        self.leds = LedStrip(strip)
        strip.box.addWidget(self.leds)
        v.addWidget(strip)

        # song map: the learned light show of this song
        smc = Card(parent=root, spacing=8)
        top = QHBoxLayout()
        top.addWidget(StrongBodyLabel("Song map", smc))
        top.addStretch(1)
        self.map_lbl = numbers(CaptionLabel("", smc))
        self.map_lbl.setAlignment(Qt.AlignRight)
        top.addWidget(self.map_lbl)
        smc.box.addLayout(top)
        self.songmap = SongMap(smc)
        smc.box.addWidget(self.songmap)
        v.addWidget(smc)

        # middle: now showing + style detection
        bot = QHBoxLayout()
        bot.setSpacing(14)
        now = Card("Now showing", root, spacing=6)
        self.fx_lbl = heading(SubtitleLabel("", now))
        self.fx_desc = BodyLabel("", now)
        self.pal_bar = PaletteBar(now)
        self.pal_lbl = CaptionLabel("", now)
        self.theme_lbl = CaptionLabel("", now)
        for w in (self.fx_lbl, self.fx_desc, self.pal_bar, self.pal_lbl, self.theme_lbl):
            now.box.addWidget(w)
        ir = QHBoxLayout()
        ir.addWidget(CaptionLabel("Intensity", now))
        self.int_bar = MiniBar(now)
        ir.addWidget(self.int_bar, 1)
        now.box.addLayout(ir)
        br = QHBoxLayout()
        br.setSpacing(8)
        b1 = PrimaryPushButton(FluentIcon.SYNC, "Next look", now)
        b2 = PushButton(FluentIcon.PALETTE, "New colours", now)
        b3 = PushButton(FluentIcon.BRUSH, "New theme", now)
        b1.setToolTip("Replace the effect for this part of the song (remembered)")
        b2.setToolTip("Pick other colours for this song (remembered)")
        b3.setToolTip("Design a completely new show for this song (remembered)")
        b1.clicked.connect(self._next_look)
        b2.clicked.connect(self._next_palette)
        b3.clicked.connect(lambda: self.engine.do(self.engine.director.new_theme))
        for b in (b1, b2, b3):
            br.addWidget(b)
        br.addStretch(1)
        now.box.addLayout(br)
        self.foot = CaptionLabel("", now)
        now.box.addWidget(self.foot)
        bot.addWidget(now, 1)

        sty = Card("Style detection", root, spacing=6)
        self.score_rows = []
        for i in range(5):
            r = QHBoxLayout()
            r.setSpacing(12)
            lbl = BodyLabel("", sty)
            lbl.setFixedWidth(170)
            if i:                                   # only the leading style is in full contrast
                lbl.setTextColor(QColor(0, 0, 0, 150), QColor(255, 255, 255, 150))
            bar = MiniBar(sty)
            pct = numbers(CaptionLabel("", sty))
            pct.setFixedWidth(34)
            pct.setAlignment(Qt.AlignRight | Qt.AlignVCenter)
            pct.setTextColor(QColor(0, 0, 0, 120), QColor(255, 255, 255, 120))
            r.addWidget(lbl)
            r.addWidget(bar, 1)
            r.addWidget(pct)
            sty.box.addLayout(r)
            self.score_rows.append((lbl, bar, pct))
        self.mood_lbl = CaptionLabel("", sty)
        self.tags_lbl = CaptionLabel("", sty)
        sty.box.addWidget(self.mood_lbl)
        sty.box.addWidget(self.tags_lbl)
        sty.box.addStretch(1)
        bot.addWidget(sty, 1)
        v.addLayout(bot)

        # spectrum (bottom of the page, takes the spare height)
        spec = Card(parent=root, spacing=6)
        top = QHBoxLayout()
        top.addWidget(StrongBodyLabel("Spectrum", spec))
        top.addStretch(1)
        self.lv_lbl = numbers(CaptionLabel("", spec))
        self.lv_lbl.setMinimumWidth(330)
        self.lv_lbl.setAlignment(Qt.AlignRight)
        top.addWidget(self.lv_lbl)
        spec.box.addLayout(top)
        self.spectrum = Spectrum(spec)
        spec.box.addWidget(self.spectrum, 1)
        v.addWidget(spec, 1)

    def _source_widget(self, parent):
        seg = SegmentedWidget(parent)
        for key, text in (("music", "Music"), ("screen", "Screen"), ("both", "Both")):
            seg.addItem(key, text, onClick=lambda *_, k=key: self._set_source(k))
        seg.setCurrentItem(self.settings.get("source", "music"))
        return seg

    def _set_source(self, src):
        self.settings["source"] = src
        seg = getattr(self, "p_source", None)
        if seg is not None and src in seg.items and seg.currentRouteKey() != src:
            seg.setCurrentItem(src)
        self.q_mode.setVisible(src not in ("screen", "midi"))
        self._sync_power()

    # ---- title-bar selector: Screen / Music / MIDI / Off
    def _build_power(self):
        self.power = SegmentedWidget(self.titleBar)
        tips = {"screen": "Ambient light from the bottom of your screen",
                "music": "Music light show",
                "midi": "A dark stage that only your MIDI controller lights: pads, keys, wheels and knobs",
                "off": "Stop sending; WLED goes back to its own state"}
        for key, text in (("screen", "Screen"), ("music", "Music"), ("midi", "MIDI"), ("off", "Off")):
            self.power.addItem(key, text, onClick=lambda *_, k=key: self._set_power(k))
            self.power.items[key].setToolTip(tips[key])
        self.titleBar.hBoxLayout.insertWidget(0, self.power, 0, Qt.AlignLeft | Qt.AlignVCenter)
        self.titleBar.hBoxLayout.insertSpacing(1, 14)
        self._sync_power()

    def _set_power(self, key):
        if key == "off":
            self._set_stream(False)
        else:
            self._set_stream(True)
            src = self.settings.get("source", "screen")
            if key in ("music", "midi"):
                self._set_source(key)
            elif src not in ("screen", "both"):
                self._set_source("screen")
        self._sync_power()

    def _sync_power(self):
        p = getattr(self, "power", None)
        if p is None:
            return
        if not self.settings.get("streaming", True):
            key = "off"
        else:
            src = self.settings.get("source")
            key = src if src in ("music", "midi") else "screen"
        if p.currentRouteKey() != key:
            p.setCurrentItem(key)
        self._sync_tray()

    def _build_screen(self):
        from .screen import list_monitors
        pg = self.screen_page
        g = pg.group("Ambient light")
        self.p_source = self._source_widget(pg.view)
        g.addSettingCard(card_with("VIDEO", "Light source",
                                   "Music show, screen colours (like HyperHDR), or screen colours that move with the music",
                                   self.p_source))
        self.mon_combo = ComboBox(pg.view)
        self.mon_combo.setMinimumWidth(320)
        self.monitors = list_monitors()
        self.mon_combo.addItems([m["label"] for m in self.monitors] or ["No monitors found"])
        cur = self.settings.get("screen_monitor", "")
        for i, m in enumerate(self.monitors):
            if (cur and m["name"] == cur) or (not cur and m["primary"]):
                self.mon_combo.setCurrentIndex(i)
        self.mon_combo.currentIndexChanged.connect(self._pick_monitor)
        g.addSettingCard(card_with("FIT_PAGE", "Monitor", "Which screen the strip follows", self.mon_combo))
        self.scr_status = card_with("INFO", "Capture", "Off")
        g.addSettingCard(self.scr_status)

        # where the strips hang around the screen: drag them into place
        lay_card = Card("Strip layout", pg.view, spacing=6)
        lay_card.box.addWidget(CaptionLabel("Where each strip hangs around the screen. The bars show the light "
                                            "the strips get right now.", lay_card))
        self.strip_layout = StripLayout(lay_card)
        self.strip_layout.setFixedHeight(300)
        self.strip_layout.moved.connect(self._strip_moved)
        lay_card.box.addWidget(self.strip_layout)
        lay_card.setFixedHeight(372)         # ExpandLayout uses the widget's own height
        pg.vbox.addWidget(lay_card)

        prev_card = Card("Capture area", pg.view, spacing=6)
        prev_card.box.addWidget(CaptionLabel("Bottom of the screen, and the LED strip it drives (live)", prev_card))
        self.band_prev = BandPreview(prev_card)
        prev_card.box.addWidget(self.band_prev)
        prev_card.setFixedHeight(176)        # ExpandLayout uses the widget's own height
        self.band_prev.setFixedHeight(110)
        pg.vbox.addWidget(prev_card)
        g2 = pg.group("Area")
        for args in (("ZOOM", "Band height", "How much of the bottom of the screen is averaged", "screen_depth",
                      3, 40, 0.01, "{:.0%}"),
                     ("LEFT_ARROW", "Strip starts at", "Left edge of the part of the screen the strip covers",
                      "screen_hstart", 0, 45, 0.01, "{:.0%}"),
                     ("RIGHT_ARROW", "Strip ends at", "Right edge of the part of the screen the strip covers",
                      "screen_hend", 55, 100, 0.01, "{:.0%}")):
            g2.addSettingCard(self._slider_card(pg.view, *args)[0])
        self.rev_sw = SwitchButton(pg.view)
        self.rev_sw.setChecked(bool(self.settings.get("screen_reverse", False)))
        self.rev_sw.checkedChanged.connect(lambda c: self._set_value("screen_reverse", bool(c)))
        self.rev_top_sw = SwitchButton(pg.view)
        self.rev_top_sw.setChecked(bool(self.settings.get("screen_reverse_top", False)))
        self.rev_top_sw.checkedChanged.connect(lambda c: self._set_value("screen_reverse_top", bool(c)))
        g2.addSettingCard(card_with("SYNC", "LED 1 is on the right", "Flip the direction of the strip", self.rev_sw))
        g2.addSettingCard(card_with("SYNC", "Top strip: LED 1 is on the right",
                                    "Flip the strip above the screen (it follows the top edge of the screen)",
                                    self.rev_top_sw))
        self.bb_sw = SwitchButton(pg.view)
        self.bb_sw.setChecked(bool(self.settings.get("screen_blackbars", True)))
        self.bb_sw.checkedChanged.connect(lambda c: self._set_value("screen_blackbars", bool(c)))
        g2.addSettingCard(card_with("MOVIE", "Skip black bars",
                                    "Ignore letterbox bars in films and use the picture above them", self.bb_sw))
        self.tb_sw = SwitchButton(pg.view)
        self.tb_sw.setChecked(bool(self.settings.get("screen_taskbar", True)))
        self.tb_sw.checkedChanged.connect(lambda c: self._set_value("screen_taskbar", bool(c)))
        g2.addSettingCard(card_with("LAYOUT", "Skip the taskbar",
                                    "Use the picture above the taskbar; fullscreen games and videos use the real bottom",
                                    self.tb_sw))
        g3 = pg.group("Colour")
        self.tame_sw = SwitchButton(pg.view)
        self.tame_sw.setChecked(bool(self.settings.get("screen_tame_white", True)))
        self.tame_sw.checkedChanged.connect(lambda c: self._set_value("screen_tame_white", bool(c)))
        g3.addSettingCard(card_with("FONT", "Tame white text & UI",
                                    "Text, menus and grey UI barely light the strip; big bright scenes, "
                                    "colour and HDR highlights still shine", self.tame_sw))
        for args in (("SPEED_HIGH", "Smoothing", "Softens fast changes (your HyperHDR uses 150 ms)",
                      "screen_smooth_ms", 0, 600, 1, "{:.0f} ms"),
                     ("SPEED_OFF", "Steady light", "Broad, flowing light like the glow behind a TV: colours blend "
                      "along the strip and glide in time", "screen_calm", 0, 100, 0.01, "{:.0%}"),
                     ("BRIGHTNESS", "Dim dark scenes", "A dark film gives a dark room instead of a grey glow",
                      "screen_dark", 0, 100, 0.01, "{:.0%}"),
                     ("PALETTE", "Saturation", "Make the screen colours richer", "screen_sat", 50, 200, 0.01,
                      "{:.0%}"),
                     ("BRIGHTNESS", "Gamma", "Lower = brighter shadows (your HyperHDR uses 1.5)", "screen_gamma",
                      100, 240, 0.01, "{:.2f}")):
            g3.addSettingCard(self._slider_card(pg.view, *args)[0])

    def _pick_monitor(self, idx):
        if 0 <= idx < len(self.monitors):
            m = self.monitors[idx]
            self._set_value("screen_monitor", "" if m["primary"] else m["name"])

    def _mode_widget(self, parent):
        seg = SegmentedWidget(parent)
        for key, text in (("auto", "Auto"), ("genre", "Style"), ("effect", "Effect")):
            seg.addItem(key, text, onClick=lambda *_, k=key: self._set_mode(k))
        seg.setCurrentItem(self.settings["mode"])
        return seg

    # --------------------------------------------------------------------- pages
    def _build_devices(self):
        pg = self.devices_page
        g = pg.group("Audio")
        self.dev_combo = ComboBox(pg.view)
        self.dev_combo.setMinimumWidth(340)
        self.dev_combo.currentIndexChanged.connect(self._pick_device)
        refresh = ToolButton(FluentIcon.SYNC, pg.view)
        refresh.setToolTip("Look for audio devices again")
        refresh.clicked.connect(lambda: self._load_devices())
        self.dev_card = card_with("SPEAKERS", "Audio source", "What the lights listen to", self.dev_combo, refresh)
        g.addSettingCard(self.dev_card)

        g = pg.group("WLED")
        self.host_edit = LineEdit(pg.view)
        self.host_edit.setText(self.settings["hosts"])
        self.host_edit.setPlaceholderText("192.168.1.50, 192.168.1.51")
        self.host_edit.setMinimumWidth(260)
        self.host_edit.returnPressed.connect(self._connect)
        con = PrimaryPushButton("Connect", pg.view)
        con.clicked.connect(self._connect)
        self.find_btn = PushButton(FluentIcon.SEARCH, "Find WLEDs", pg.view)
        self.find_btn.clicked.connect(lambda: self._find_wleds(auto=False))
        g.addSettingCard(card_with("IOT", "WLED devices", "IP address or name; several separated by commas",
                                   self.host_edit, con, self.find_btn))
        self.wled_card = card_with("CONNECT", "Status", "Connecting…")
        g.addSettingCard(self.wled_card)
        self.wled_group = g
        # where each strip hangs: floor (bottom), truss (top) or a mirror of the floor
        self.pos_keys = ["bottom", "top", "mirror", "left", "right", "behind"]
        self.pos_names = ["Bottom · stage floor", "Top · truss above", "Copy · same as bottom",
                          "Left · left half of the show", "Right · right half of the show",
                          "Behind · soft backlight"]
        self.edge_keys = ["", "bottom", "top", "left", "right"]
        self.edge_names = ["Screen: automatic", "Screen: bottom", "Screen: top", "Screen: left", "Screen: right"]
        self.strip_cards = []
        for _ in range(4):
            cb = ComboBox(pg.view)
            cb.addItems(self.pos_names)
            cb.setMinimumWidth(215)
            cb.setToolTip("Music: where this strip hangs in the show")
            eb = ComboBox(pg.view)                       # Screen mode: which edge of the screen it follows
            eb.addItems(self.edge_names)
            eb.setMinimumWidth(150)
            eb.setToolTip("Screen: the edge of the screen this strip sits at. "
                          "Left and right run from the top of the screen down.")
            mb = CheckBox("Mirrored", pg.view)
            mb.setToolTip("The strip is mounted the other way round: LED 1 at the far end")
            card = card_with("ALIGNMENT", "Strip", "", cb, eb, mb)
            cb.currentIndexChanged.connect(lambda i, c=card: self._set_position(c, i))
            eb.currentIndexChanged.connect(lambda i, c=card: self._set_edge(c, i))
            mb.toggled.connect(lambda on, c=card: self._set_mirror(c, on))
            card.combo, card.edge_combo, card.mirror_box, card.host = cb, eb, mb, None
            g.addSettingCard(card)
            card.hide()
            self.strip_cards.append(card)
        self.p_stream = SwitchButton(pg.view)
        self.p_stream.setChecked(bool(self.settings["streaming"]))
        self.p_stream.checkedChanged.connect(self._set_stream)
        g.addSettingCard(card_with("PLAY", "Stream to WLED", "Send the light show to the strip", self.p_stream))
        self.white_sw = SwitchButton(pg.view)
        self.white_sw.setChecked(bool(self.settings.get("rgbw_white", False)))
        self.white_sw.checkedChanged.connect(lambda c: self._set_flag("rgbw_white", c))
        g.addSettingCard(card_with("BRIGHTNESS", "Use the white LEDs (RGBW strips)",
                                   "Whites and blinders come from the white LEDs. Set WLED's auto-white "
                                   "to None; up to 367 LEDs", self.white_sw))

        # the RGB inside the PC (graphics card, motherboard, ARGB fans, RAM) through OpenRGB
        g = pg.group("PC lighting")
        self.pc_keys = ["follow", "off", "leave"]
        self.pc_combo = ComboBox(pg.view)
        self.pc_combo.addItems(["Follow the show", "Dark while RAVE runs", "Leave alone"])
        self.pc_combo.setMinimumWidth(230)
        cur = self.settings.get("pc_lights", "follow")
        self.pc_combo.setCurrentIndex(self.pc_keys.index(cur) if cur in self.pc_keys else 0)
        self.pc_combo.currentIndexChanged.connect(lambda i: self._set_value("pc_lights", self.pc_keys[i]))
        self.pc_card = card_with("GAME", "PC RGB", "Graphics card, motherboard, fans and RAM via OpenRGB",
                                 self.pc_combo)
        g.addSettingCard(self.pc_card)
        g.addSettingCard(self._slider_card(pg.view, "BRIGHTNESS", "PC RGB brightness",
                                           "How bright the PC lighting plays along", "pc_lights_brightness",
                                           10, 100, 0.01, "{:.0%}")[0])
        self.pc_auto_sw = SwitchButton(pg.view)
        self.pc_auto_sw.setChecked(bool(self.settings.get("pc_lights_autostart", True)))
        self.pc_auto_sw.checkedChanged.connect(lambda c: self._set_value("pc_lights_autostart", bool(c)))
        g.addSettingCard(card_with("POWER_BUTTON", "Start OpenRGB automatically",
                                   "Runs OpenRGB hidden in server mode when it isn't open", self.pc_auto_sw))

        # the lights around the house (Hue, IKEA, WiZ...) through Home Assistant
        g = pg.group("Home Assistant")
        self.ha_url_edit = LineEdit(pg.view)
        self.ha_url_edit.setText(self.settings.get("ha_url", ""))
        self.ha_url_edit.setPlaceholderText("http://homeassistant.local:8123")
        self.ha_url_edit.setMinimumWidth(300)
        self.ha_url_edit.returnPressed.connect(self._ha_connect)
        g.addSettingCard(card_with("HOME", "Home Assistant", "Its address; port 8123 unless you give another",
                                   self.ha_url_edit))
        self.ha_token_edit = PasswordLineEdit(pg.view)
        self.ha_token_edit.setText(self.settings.get("ha_token", ""))
        self.ha_token_edit.setPlaceholderText("Long-lived access token")
        self.ha_token_edit.setMinimumWidth(300)
        self.ha_token_edit.returnPressed.connect(self._ha_connect)
        get_tok = PushButton(FluentIcon.LINK, "Get one", pg.view)
        get_tok.setToolTip("Opens your Home Assistant profile: Security → Long-lived access tokens → Create token")
        get_tok.clicked.connect(self._ha_token_page)
        con = PrimaryPushButton("Connect", pg.view)
        con.clicked.connect(self._ha_connect)
        g.addSettingCard(card_with("FINGERPRINT", "Access token",
                                   "Create one in Home Assistant under your profile → Security",
                                   self.ha_token_edit, get_tok, con))
        self.ha_keys = ["follow", "off", "leave"]
        self.ha_combo = ComboBox(pg.view)
        self.ha_combo.addItems(["Follow the show", "Dark while RAVE runs", "Leave alone"])
        self.ha_combo.setMinimumWidth(230)
        cur = self.settings.get("ha_lights", "follow")
        self.ha_combo.setCurrentIndex(self.ha_keys.index(cur) if cur in self.ha_keys else 0)
        self.ha_combo.currentIndexChanged.connect(lambda i: self._set_value("ha_lights", self.ha_keys[i]))
        pick = PushButton(FluentIcon.CHECKBOX, "Choose lights", pg.view)
        pick.clicked.connect(self._ha_choose)
        self.ha_card = card_with("CONSTRACT", "House lights", "Not set up", self.ha_combo, pick)
        g.addSettingCard(self.ha_card)
        self.ha_pace_keys = ["smooth", "fast"]
        self.ha_pace_combo = ComboBox(pg.view)
        self.ha_pace_combo.addItems(["Smooth · Zigbee, Hue, Z-Wave", "Fast · Wi-Fi bulbs"])
        self.ha_pace_combo.setMinimumWidth(230)
        cur = self.settings.get("ha_pace", "smooth")
        self.ha_pace_combo.setCurrentIndex(self.ha_pace_keys.index(cur) if cur in self.ha_pace_keys else 0)
        self.ha_pace_combo.currentIndexChanged.connect(lambda i: self._set_value("ha_pace", self.ha_pace_keys[i]))
        g.addSettingCard(card_with("SPEED_HIGH", "Pace",
                                   "How often each light gets a new colour. Room lights glide with the song; "
                                   "they can't keep up with the beat", self.ha_pace_combo))
        g.addSettingCard(self._slider_card(pg.view, "BRIGHTNESS", "House lights brightness",
                                           "How bright the lights around the house play along", "ha_brightness",
                                           10, 100, 0.01, "{:.0%}")[0])
        self._ha_pick_wait = None          # lights_seq the picker waits to pass (it opens when they arrive)
        self._ha_asked = False             # Connect opened the picker by itself once this session

    # ---- Home Assistant
    def _ha_connect(self):
        self.settings["ha_url"] = self.ha_url_edit.text().strip()
        self.settings["ha_token"] = self.ha_token_edit.text().strip()
        save_settings(self.settings)
        self.engine.homelights.refresh_lights()     # (re)connect and read its lights
        if self.settings["ha_token"] and self.settings.get("ha_entities") is None and not self._ha_asked:
            self._ha_asked = True          # the first time: choose the lights as soon as we're in
            self._ha_pick_wait = -1

    def _ha_token_page(self):
        from .homeassistant import http_url
        QDesktopServices.openUrl(QUrl(http_url(self.ha_url_edit.text()) + "/profile/security"))

    def _ha_choose(self):
        hl = self.engine.homelights
        if not self.settings.get("ha_token"):
            InfoBar.warning("Home Assistant", "Enter its address and an access token, then Connect", parent=self,
                            position=InfoBarPosition.TOP_RIGHT, duration=3000)
            return
        self._ha_pick_wait = hl.lights_seq       # open once a fresh list of lights is in
        hl.refresh_lights()

    def _ha_poll(self):
        hl = self.engine.homelights
        set_text_card(self.ha_card, hl.status.replace("Home Assistant: ", "").capitalize())
        if self._ha_pick_wait is None or hl.lights is None or hl.lights_seq <= self._ha_pick_wait:
            return
        self._ha_pick_wait = None
        dlg = LightPicker(hl.lights, self.settings.get("ha_entities"), self)
        if dlg.exec():
            self.settings["ha_entities"] = dlg.chosen()
            save_settings(self.settings)

    def _slider_card(self, parent, icon_name, title, content, key, lo, hi, scale, fmt):
        s = Slider(Qt.Horizontal, parent)
        s.setRange(lo, hi)
        s.setFixedWidth(240)
        val = BodyLabel("", parent)
        val.setFixedWidth(56)
        val.setAlignment(Qt.AlignRight | Qt.AlignVCenter)

        def changed(x):
            val.setText(fmt.format(x * scale))
            self._set_slider(key, x * scale)
        s.setValue(int(round(self.settings[key] / scale)))
        val.setText(fmt.format(self.settings[key]))
        s.valueChanged.connect(changed)
        self._sliders.setdefault(key, []).append((s, scale))
        return card_with(icon_name, title, content, val, s), s

    def _build_lights(self):
        pg = self.lights_page
        g = pg.group("Show")
        self.p_mode = self._mode_widget(pg.view)
        self.mode_card = card_with("ROBOT", "What drives the lights", MODE_HINTS[self.settings["mode"]], self.p_mode)
        g.addSettingCard(self.mode_card)
        self.genre_combo = ComboBox(pg.view)
        self.genre_combo.addItems([GENRE_NAMES[x] for x in GENRES])
        self.genre_combo.setCurrentText(GENRE_NAMES.get(self.settings["lock_genre"], GENRE_NAMES["edm"]))
        self.genre_combo.setMinimumWidth(240)
        self.genre_combo.currentTextChanged.connect(self._lock_genre)
        g.addSettingCard(card_with("MUSIC", "Style", "Used in Style mode", self.genre_combo))
        self.effect_combo = ComboBox(pg.view)
        self.effect_combo.addItems([n for n in EFFECTS if n != "Idle Glow"])
        self.effect_combo.setCurrentText(self.settings["lock_effect"])
        self.effect_combo.setMinimumWidth(240)
        self.effect_combo.currentTextChanged.connect(self._lock_effect)
        g.addSettingCard(card_with("TILES", "Effect", "Used in Effect mode", self.effect_combo))
        self.pal_combo = ComboBox(pg.view)
        self.pal_combo.addItems(["Automatic (per song)"] + [p.replace("_", " ") for p in PALETTES])
        cur = self.settings["lock_palette"]
        self.pal_combo.setCurrentText(cur.replace("_", " ") if cur else "Automatic (per song)")
        self.pal_combo.setMinimumWidth(240)
        self.pal_combo.currentTextChanged.connect(self._lock_palette)
        g.addSettingCard(card_with("PALETTE", "Colours", "Fix one palette for everything, or let each song choose",
                                   self.pal_combo))
        self._apply_mode_enabled()

        g = pg.group("Look")
        c, self.p_bright = self._slider_card(pg.view, "BRIGHTNESS", "Brightness", "Overall brightness of the strip",
                                             "brightness", 5, 100, 0.01, "{:.0%}")
        self.p_bright.valueChanged.connect(lambda x: self._sync_bright(x, self.q_bright))
        self.q_bright.valueChanged.connect(lambda x: self._sync_bright(x, self.p_bright))
        g.addSettingCard(c)
        g.addSettingCard(self._slider_card(pg.view, "MICROPHONE", "Sensitivity", "How strongly quiet music reacts",
                                           "sensitivity", 40, 200, 0.01, "{:.1f}×")[0])
        g.addSettingCard(self._slider_card(pg.view, "SPEED_HIGH", "Speed", "Movement speed of effects",
                                           "speed", 40, 200, 0.01, "{:.1f}×")[0])
        g.addSettingCard(self._slider_card(pg.view, "SPEED_HIGH", "Smoothness",
                                           "Light eases in and out like stage lamps (music); 0 % = hard LED edges",
                                           "smoothness", 0, 100, 0.01, "{:.0%}")[0])
        g.addSettingCard(self._slider_card(pg.view, "CONSTRACT", "Colour saturation", "Pastel ↔ vivid",
                                           "saturation", 30, 150, 0.01, "{:.0%}")[0])
        self.strobe_sw = SwitchButton(pg.view)
        self.strobe_sw.setChecked(bool(self.settings["strobe"]))
        self.strobe_sw.checkedChanged.connect(lambda c: self._set_flag("strobe", c))
        g.addSettingCard(card_with("CALORIES", "Strobe on drops", "Hard white flashes at drops in EDM and metal",
                                   self.strobe_sw))

    def _build_settings(self):
        pg = self.settings_page
        g = pg.group("Song recognition")
        self.ai_sw = SwitchButton(pg.view)
        self.ai_sw.setChecked(bool(self.settings["use_ai"]))
        self.ai_sw.checkedChanged.connect(lambda c: self._set_flag("use_ai", c))
        self.ai_card = card_with("ROBOT", "AI genre model", "Runs locally on this PC", self.ai_sw)
        g.addSettingCard(self.ai_card)
        self.online_sw = SwitchButton(pg.view)
        self.online_sw.setChecked(bool(self.settings.get("online_genres", True)))
        self.online_sw.checkedChanged.connect(lambda c: self._set_value("online_genres", bool(c)))
        self.pre_sw = SwitchButton(pg.view)
        self.pre_sw.setChecked(bool(self.settings.get("prelisten", True)))
        self.pre_sw.checkedChanged.connect(lambda c: self._set_value("prelisten", bool(c)))
        self.cover_sw = SwitchButton(pg.view)
        self.cover_sw.setChecked(bool(self.settings.get("cover_colours", True)))
        self.cover_sw.checkedChanged.connect(lambda c: self._set_flag("cover_colours", c))
        g.addSettingCard(card_with("PALETTE", "Colours from the album cover",
                                   "A song's lights take the colours of its cover art, unless you picked "
                                   "colours for it yourself. Covers without colour keep the style's palette",
                                   self.cover_sw))
        g.addSettingCard(card_with("HEADPHONE", "Pre-listen to song previews",
                                   "New songs: RAVE analyses the official 30 s preview (Deezer) right away for "
                                   "style, tempo and colours, and plays that part in sync when it comes up",
                                   self.pre_sw))
        self.full_sw = SwitchButton(pg.view)
        self.full_sw.setChecked(bool(self.settings.get("prelearn_full", False)))
        self.full_sw.checkedChanged.connect(lambda c: self._set_value("prelearn_full", bool(c)))
        g.addSettingCard(card_with("DOWNLOAD", "Pre-learn whole songs (YouTube)",
                                   "New songs: RAVE fetches the album version from YouTube Music, learns all of it "
                                   "in ~10 s and deletes the audio, so the first play is already in sync. "
                                   "Checked against the official preview. Uses yt-dlp; downloading is against "
                                   "YouTube's terms, so it's off by default", self.full_sw))
        g.addSettingCard(card_with("GLOBE", "Look up genres online",
                                   "Asks MusicBrainz (and Deezer as backup) what the artist plays. Only artist and "
                                   "title are sent, once per artist, then cached", self.online_sw))
        self.model_keys = ["effnet", "maest", "ast"]
        self.model_names = {"effnet": "Discogs-EffNet  (default, 400 styles)",
                            "maest": "MAEST  (most accurate, 30 s, 348 MB)",
                            "ast": "AudioSet AST  (old general model)"}
        self.model_combo = ComboBox(pg.view)
        self.model_combo.addItems([self.model_names[k] for k in self.model_keys])
        cur = self.settings.get("genre_model", "effnet")
        self.model_combo.setCurrentIndex(self.model_keys.index(cur) if cur in self.model_keys else 0)
        self.model_combo.setMinimumWidth(300)
        self.model_combo.currentIndexChanged.connect(self._pick_model)
        self.dl_btn = PrimaryPushButton(FluentIcon.DOWNLOAD, "Download", pg.view)
        self.dl_btn.clicked.connect(self._download)
        self.dl_btn.hide()
        self.dl_bar = ProgressBar(pg.view)
        self.dl_bar.setFixedWidth(140)
        self.dl_bar.setRange(0, 100)
        self.dl_bar.hide()
        self.model_card = card_with("DOWNLOAD", "Genre model", "Checking…", self.dl_bar, self.dl_btn,
                                    self.model_combo)
        g.addSettingCard(self.model_card)

        g = pg.group("Behaviour")
        self.sil_combo = ComboBox(pg.view)
        self.sil_combo.addItems(list(SILENCE_OPTS))
        inv = {v: k for k, v in SILENCE_OPTS.items()}
        self.sil_combo.setCurrentText(inv.get(self.settings["silence"], "Hand back to WLED"))
        self.sil_combo.setMinimumWidth(200)
        self.sil_combo.currentTextChanged.connect(lambda t: self._set_value("silence", SILENCE_OPTS[t]))
        g.addSettingCard(card_with("PAUSE", "When there is no sound", "What the strip does during silence",
                                   self.sil_combo))
        from . import winstart
        self.autostart_sw = SwitchButton(pg.view)
        self.autostart_sw.setChecked(winstart.is_enabled())
        self.autostart_sw.checkedChanged.connect(self._set_autostart)
        g.addSettingCard(card_with("POWER_BUTTON", "Start with Windows",
                                   "RAVE starts quietly in the system tray when you sign in", self.autostart_sw))
        self.tray_sw = SwitchButton(pg.view)
        self.tray_sw.setChecked(bool(self.settings.get("close_to_tray", True)))
        self.tray_sw.checkedChanged.connect(lambda c: self._set_value("close_to_tray", bool(c)))
        g.addSettingCard(card_with("MINIMIZE", "Close to the tray",
                                   "The window's close button keeps the lights running in the tray; "
                                   "quit from the tray icon's menu", self.tray_sw))
        g = pg.group("Song learning")
        self.learn_sw = SwitchButton(pg.view)
        self.learn_sw.setChecked(bool(self.settings.get("learn_songs", True)))
        self.learn_sw.checkedChanged.connect(lambda c: self._set_value("learn_songs", bool(c)))
        g.addSettingCard(card_with("EDUCATION", "Learn songs",
                                   "First play: RAVE studies the song. Next plays: style known instantly and "
                                   "the show runs ahead of time, exactly on beats and drops", self.learn_sw))
        g.addSettingCard(self._slider_card(pg.view, "SYNC", "Light timing",
                                           "0 = automatic lag compensation. + = lights later (slow speakers), "
                                           "- = even earlier", "sync_ms", -150, 300, 1, "{:+.0f} ms")[0])
        forget_l = PushButton(FluentIcon.DELETE, "Forget all", pg.view)
        forget_l.clicked.connect(self._forget_learned)
        self.learned_card = card_with("LIBRARY", "Learned songs", "…", forget_l)
        g.addSettingCard(self.learned_card)

        g = pg.group("Song themes")
        forget = PushButton(FluentIcon.DELETE, "Forget all", pg.view)
        forget.clicked.connect(self._forget_themes)
        self.themes_card = card_with("LIBRARY", "Remembered songs", "…", forget)
        g.addSettingCard(self.themes_card)

        g = pg.group("About")
        self.about_card = card_with("INFO", "RAVE", "RAVE Ain't a Visualizer, Exactly")
        g.addSettingCard(self.about_card)

    # --------------------------------------------------------------------- actions
    def _load_devices(self, initial=False):
        cap = self.engine.capture or AudioCapture()
        self.engine.capture = cap
        self.devices = cap.list_devices()
        self._updating = True
        self.dev_combo.clear()
        for d in self.devices:
            self.dev_combo.addItem(d.label, FluentIcon.SPEAKERS if d.kind == "loopback" else FluentIcon.MICROPHONE)
        if not self.devices:
            self.dev_combo.addItem("No audio devices found")
        want = self.settings.get("device", "")
        dev = next((d for d in self.devices if d.name == want), None) if want else None
        if dev is None:
            dev = cap.device and next((d for d in self.devices if d.name == cap.device.name), None)
        if dev is None and initial:
            dev = cap.default_device(self.devices)
        if dev:
            self.dev_combo.setCurrentIndex(self.devices.index(dev))
        self._updating = False
        if initial and dev:
            self._start_device(dev)

    def _pick_device(self, idx):
        if self._updating or not (0 <= idx < len(self.devices)):
            return
        dev = self.devices[idx]
        if self.engine.capture and self.engine.capture.device and self.engine.capture.device.name == dev.name:
            return
        self._start_device(dev)

    def _start_device(self, dev):
        try:
            self.engine.start_audio(dev)
            self.settings["device"] = "" if dev.is_default else dev.name
            kind = "what this PC plays" if dev.kind == "loopback" else "microphone / line-in"
            self.dev_card.setContent(f"Capturing {kind} · {dev.rate // 1000} kHz · {dev.channels} channels")
        except Exception as e:
            self.dev_card.setContent(f"Could not open device: {e}")

    def _connect(self):
        hosts = self.host_edit.text().strip()
        self.settings["hosts"] = hosts
        self.wled_card.setContent("Connecting…")
        self._wled_seen = set()
        self.engine.set_hosts(hosts)
        self._update_strip_cards()

    def _update_strip_cards(self):
        targets = self.engine.targets
        before = [c.isHidden() for c in self.strip_cards]
        for i, card in enumerate(self.strip_cards):
            if i < len(targets):
                t = targets[i]
                card.host = t.host
                card.combo.blockSignals(True)
                card.combo.setCurrentIndex(self.pos_keys.index(t.position) if t.position in self.pos_keys else 0)
                card.combo.blockSignals(False)
                for w, value in ((card.edge_combo, self.edge_keys.index(t.edge) if t.edge in self.edge_keys else 0),
                                 (card.mirror_box, bool(t.mirror))):
                    w.blockSignals(True)
                    w.setCurrentIndex(value) if w is card.edge_combo else w.setChecked(value)
                    w.blockSignals(False)
                card.setTitle(f"{t.name if t.online else 'WLED'} · {t.host}")
                card.setContent(f"{t.n} LEDs · where this strip hangs" if t.n else "where this strip hangs")
                card.show()
            else:
                card.host = None
                card.hide()
        if [c.isHidden() for c in self.strip_cards] != before:      # let the settings group resize
            self.wled_group.adjustSize()
            self.devices_page.view.adjustSize()

    def _set_position(self, card, idx):
        if not card.host:
            return
        key = self.pos_keys[idx]
        self.settings.setdefault("positions", {})[card.host] = key
        for t in self.engine.targets:
            if t.host == card.host:
                t.position = key

    def _strip_moved(self, host, edge, a, b, mirror):
        """A strip was dragged in the layout editor (Screen page)."""
        st = self.settings
        st.setdefault("edges", {})[host] = edge
        st.setdefault("spans", {})[host] = [round(a, 4), round(b, 4)]
        st.setdefault("mirrors", {})[host] = bool(mirror)
        for t in self.engine.targets:
            if t.host == host:
                t.edge, t.span, t.mirror = edge, (a, b), bool(mirror)
        self._update_strip_cards()

    def _set_edge(self, card, idx):
        if not card.host:
            return
        key = self.edge_keys[idx]
        self.settings.setdefault("edges", {})[card.host] = key
        for t in self.engine.targets:
            if t.host == card.host:
                t.edge = key

    def _set_mirror(self, card, on):
        if not card.host:
            return
        self.settings.setdefault("mirrors", {})[card.host] = bool(on)
        for t in self.engine.targets:
            if t.host == card.host:
                t.mirror = bool(on)

    def _find_wleds(self, auto: bool):
        """Scan the LAN for WLEDs; new ones are added (the first new one as the top strip)."""
        import threading
        from .output import discover
        if not auto:
            self.find_btn.setEnabled(False)
            self.find_btn.setText("Searching…")

        def run():
            self._discovered = discover()
        self._discovered = None
        self._discover_auto = auto
        threading.Thread(target=run, daemon=True).start()

    def _apply_discovery(self):
        found, self._discovered = self._discovered, None
        self.find_btn.setEnabled(True)
        self.find_btn.setText("Find WLEDs")
        hosts = [h.strip() for h in self.settings.get("hosts", "").split(",") if h.strip()]
        new = [d for d in found if d["host"] not in hosts]
        pos = self.settings.setdefault("positions", {})
        if hosts and hosts[0] not in pos:
            pos[hosts[0]] = "bottom"
        for k, d in enumerate(new):
            hosts.append(d["host"])
            pos[d["host"]] = "top" if (k == 0 and "top" not in pos.values()) else "mirror"
        if new:
            self.settings["hosts"] = ",".join(hosts)
            self.host_edit.setText(self.settings["hosts"])
            self._connect()
            names = ", ".join(f"{d['host']} ({d['leds']} LEDs)" for d in new)
            InfoBar.success("New WLED found", f"Added {names}" + (" above the bottom strip" if len(new) == 1 else ""),
                            parent=self, position=InfoBarPosition.TOP_RIGHT, duration=4000)
        elif not self._discover_auto:
            InfoBar.info("Find WLEDs", f"{len(found)} WLED{'s' if len(found) != 1 else ''} on the network, "
                         "all already added", parent=self, position=InfoBarPosition.TOP_RIGHT, duration=3000)
        self.settings["strips_checked"] = True

    def _set_stream(self, on):
        self.settings["streaming"] = bool(on)
        sw = self.p_stream
        if sw.isChecked() != bool(on):
            sw.blockSignals(True)
            sw.setChecked(bool(on))
            sw.blockSignals(False)
        self._sync_power()

    def _set_mode(self, mode):
        self.settings["mode"] = mode
        for seg in (getattr(self, "q_mode", None), getattr(self, "p_mode", None)):
            if seg is not None and seg.currentRouteKey() != mode:
                seg.blockSignals(True)
                seg.setCurrentItem(mode)
                seg.blockSignals(False)
        if hasattr(self, "mode_card"):
            self.mode_card.setContent(MODE_HINTS[mode])
            self._apply_mode_enabled()
        self.engine.apply_settings()

    def _apply_mode_enabled(self):
        m = self.settings["mode"]
        self.genre_combo.setEnabled(m == "genre")
        self.effect_combo.setEnabled(m == "effect")

    def _sync_bright(self, x, other):
        if other.value() != x:
            other.setValue(x)       # the other slider's own handler updates its label and the setting

    def _set_slider(self, key, value):
        self.settings[key] = int(value) if key == "sync_ms" else float(value)
        self.engine.apply_settings()

    def _set_flag(self, key, on):
        self.settings[key] = bool(on)
        self.engine.apply_settings()

    def _set_value(self, key, value):
        self.settings[key] = value
        self.engine.apply_settings()

    def _lock_genre(self, name):
        self.settings["lock_genre"] = next(g for g in GENRES if GENRE_NAMES[g] == name)
        self.engine.apply_settings()

    def _lock_effect(self, name):
        if name in EFFECTS:
            self.settings["lock_effect"] = name
            self.engine.apply_settings()

    def _lock_palette(self, text):
        self.settings["lock_palette"] = "" if text.startswith("Automatic") else text.replace(" ", "_")
        self.engine.apply_settings()

    def _next_look(self):
        d = self.engine.director
        if d.mode == "effect":
            names = [n for n in EFFECTS if n != "Idle Glow"]
            i = (names.index(d.lock_effect) + 1) % len(names) if d.lock_effect in names else 0
            self.effect_combo.setCurrentText(names[i])
        else:
            self.engine.do(d.next_look)

    def _next_palette(self):
        d = self.engine.director
        if d.lock_palette:
            names = list(PALETTES)
            nxt = names[(names.index(d.lock_palette) + 1) % len(names)]
            self.pal_combo.setCurrentText(nxt.replace("_", " "))
        else:
            self.engine.do(d.new_colours)

    def _pick_model(self, idx):
        kind = self.model_keys[idx]
        self.settings["genre_model"] = kind
        self.engine.genre.switch_model(kind)

    def _download(self):
        kind = self.settings.get("genre_model", "effnet")
        self.dl_btn.setEnabled(False)
        self.dl_bar.setValue(0)
        self.dl_bar.show()
        self.engine.genre.classifier.download(kind)

    def _forget_learned(self):
        from .learn import SongLearner
        n = SongLearner.count()
        box = MessageBox("Forget all learned songs?",
                         f"{n} learned song{'s' if n != 1 else ''} will be studied again the next time they play.", self)
        if box.exec():
            SongLearner.forget_all()
            InfoBar.success("Done", "All learned songs forgotten", parent=self, position=InfoBarPosition.TOP_RIGHT,
                            duration=2500)

    def _forget_themes(self):
        st = self.engine.director.store
        box = MessageBox("Forget all song themes?",
                         f"{len(st)} songs will get a freshly designed show next time they play.", self)
        if box.exec():
            for k in list(st.data):
                st.forget(k)
            InfoBar.success("Done", "All song themes forgotten", parent=self, position=InfoBarPosition.TOP_RIGHT,
                            duration=2500)

    def closeEvent(self, e):
        tray = getattr(self, "tray", None)
        if (not getattr(self, "_quitting", False) and tray is not None and tray.isVisible()
                and self.settings.get("close_to_tray", True)):
            e.ignore()                                  # keep running: the lights stay on
            self.hide()
            save_settings(self.settings)
            if not self.settings.get("_tray_hint_shown"):
                self.settings["_tray_hint_shown"] = True
                tray.showMessage("RAVE keeps running", "The lights stay on. Open RAVE or quit it from this icon.",
                                 app_icon(), 4000)
            return
        self.shutdown()
        super().closeEvent(e)
        QApplication.instance().quit()

    def shutdown(self):
        """Stop everything once (window quit, tray Quit, or Windows signing out)."""
        if getattr(self, "_shut", False):
            return
        self._shut = True
        self.timer.stop()
        self.vis_page.shutdown()
        save_settings(self.settings)
        self.engine.stop()
        if getattr(self, "tray", None) is not None:
            self.tray.hide()

    # --------------------------------------------------------------------- tray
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
        for key, text in (("screen", "Screen"), ("music", "Music"), ("midi", "MIDI"), ("off", "Off")):
            a = QAction(text, menu, checkable=True)
            a.triggered.connect(lambda _=False, k=key: self._set_power(k))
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
            if self.isVisible() and not self.isMinimized():
                self.hide()
            else:
                self.show_from_tray()

    def show_from_tray(self):
        self.show()
        self.setWindowState((self.windowState() & ~Qt.WindowMinimized) | Qt.WindowActive)
        self.raise_()
        self.activateWindow()

    def quit_app(self):
        self._quitting = True
        self.close()

    def _sync_tray(self):
        if getattr(self, "tray", None) is None:
            return
        src = self.settings.get("source")
        key = "off" if not self.settings.get("streaming", True) else (src if src in ("music", "midi") else "screen")
        self.tray_modes[key].setChecked(True)
        tips = dict(screen="Screen light", music="Music light show", midi="MIDI controller", off="Off")
        self.tray.setToolTip(f"RAVE · {tips[key]}")

    def _set_autostart(self, on):
        from . import winstart
        if not winstart.set_enabled(bool(on)):
            InfoBar.error("Start with Windows", "Couldn't change the Windows startup entry", parent=self,
                          position=InfoBarPosition.TOP_RIGHT, duration=3000)

    # --------------------------------------------------------------------- refresh
    def resizeEvent(self, ev):
        self._resizing_until = time.perf_counter() + 0.25
        super().resizeEvent(ev)

    def _tick(self):
        self._tick_n += 1
        resizing = time.perf_counter() < getattr(self, "_resizing_until", 0)
        if resizing and self._tick_n % 3:
            return                       # while resizing, leave the frame budget to the layout
        e = self.engine
        with e.lock:
            frame = e.frame.copy()
            ftop = None if e.frame_top is None else e.frame_top.copy()
            f = e.features
        d = e.director
        pal = d._current_palette()
        if self.stackedWidget.currentWidget() is self.home:   # only paint what is visible
            # slight lift so dark palettes stay readable on the dark Mica background
            lift = lambda fr: (np.power(fr / 255.0, 0.8) * 255).astype(np.uint8)
            self.leds.set_frame(lift(frame), None if ftop is None else lift(ftop))
            cols = pal(np.arange(24) / 24 * 0.7 + d.shift) * 255
            self.spectrum.set_data(f.bands, [QColor(int(c[0]), int(c[1]), int(c[2])) for c in cols],
                                   f.beat, f.kick)
            if self._tick_n % 6 == 0:           # song map at ~10 Hz (only the playhead repaints)
                self._refresh_map(f)
        if self.vis_page.wants_data():          # GPU visualizer: frames come from the engine itself
            self.vis_page.set_style(pal.lut, self.settings.get("brightness", 1.0))
        if self.stackedWidget.currentWidget() is self.screen_page and self._tick_n % 2 == 0:
            st = self.settings
            self.band_prev.set_data(e.screen.amb.band_img, frame / 255.0, st.get("screen_hstart", 0.0),
                                    st.get("screen_hend", 1.0), st.get("screen_reverse", False))
            if self._tick_n % 6 == 0:            # the strip layout at ~10 Hz
                items = []
                for t in e.targets:
                    a, b = e.span_of(t)
                    items.append(dict(host=t.host, name=t.name if t.online else t.host, n=t.n, edge=e.edge_of(t),
                                      a=a, b=b, mirror=bool(t.mirror)))
                sw, sh = e.screen.grabber.size
                self.strip_layout.set_items(items, dict(e.strip_preview), sw / sh if sw and sh else None)
        if self.stackedWidget.currentWidget() is self.controller_page and self._tick_n % 2 == 0:
            self.controller.refresh(slow=self._tick_n % 6 == 0)
        if self.stackedWidget.currentWidget() is self.game_page and self._tick_n % 6 == 0:
            self.game_panel.refresh(slow=self._tick_n % 30 == 0)
        if e.game.dirty and self._tick_n % 300 == 0:  # the pad game changed a setting (its timing, the difficulty)
            e.game.dirty = False
            save_settings(self.settings)
        while e.midi.changed:                        # a knob on the controller changed a setting
            key = e.midi.changed.pop()
            for s, scale in self._sliders.get(key, []):
                want = int(round(self.settings[key] / scale))
                if s.value() != want:
                    s.setValue(want)
        if not resizing and self._tick_n % 6 == 0:   # text at ~10 Hz keeps the layout calm
            self._refresh_text(f, pal)

    def _refresh_map(self, f):
        e = self.engine
        d = e.director
        lr = e.learner
        song = lr.song
        m = self.songmap
        if self.settings.get("source", "music") in ("screen", "midi"):
            m.set_placeholder("Song map", "Switch to Music or Both to see the light map of the song that's playing")
            set_text(self.map_lbl, "")
            return
        if song is None:
            rec = lr.rec
            if rec is not None:
                dur = rec.duration if rec.duration and rec.duration > rec.pos0 + 1 else 0.0
                done = rec.song_time()
                m.set_placeholder(f"Learning this song…  {fmt_time(done)}" + (f" / {fmt_time(dur)}" if dur else ""),
                                  "This song is being learned — its light map appears from the next play",
                                  (done / dur) if dur else None)
                set_text(self.map_lbl, "Recording…")
            elif getattr(lr, "analyzing", 0):
                m.set_placeholder("Analysing the last song…", "Finding its beat grid, parts, drops and movements")
                set_text(self.map_lbl, "Analysing…")
            elif f.silent:
                m.set_placeholder("No song playing", "Play a song from the start and RAVE learns its light show")
                set_text(self.map_lbl, "")
            else:
                m.set_placeholder("This song hasn't been learned yet",
                                  "Play it from the start once — its light map appears from the next play")
                set_text(self.map_lbl, "")
            return
        t = d.theme
        try:
            specs = dict(t.group_palettes) if t is not None else {}
        except RuntimeError:                    # changed by the engine thread mid-copy; next tick
            specs = m.specs
        m.set_song(song, specs, (t.palette if t is not None else "") or d.pal_name)
        sy = lr.sync
        pos = sy.time(time.perf_counter()) if (sy is not None and sy.locked) else None
        m.set_pos(pos)
        info = f"{len(song.sections)} parts · {len(song.movements)} movements"
        if len(song.drops):
            info += f" · {len(song.drops)} drop{'s' if len(song.drops) != 1 else ''}"
        where = f"{fmt_time(pos)} / {fmt_time(song.end)}" if pos is not None else "finding the position…"
        set_text(self.map_lbl, f"{info} · {where}")

    def _refresh_text(self, f, pal):
        e = self.engine
        d = e.director
        g = e.genre.tracker.result
        shown = d.genre if d.mode != "effect" else g.genre
        music_on = self.settings.get("source", "music") not in ("screen", "midi")
        if f.silent:
            self.badge.set_state("none")
            set_text(self.g_name, "Waiting for music…")
        else:
            name, ic = GENRE_NAMES.get(shown, shown), shown
            if d.mode == "genre":
                name += "  (locked)"
            elif shown == "none" and g.updated == 0:
                name, ic = "Listening…", "listening"
            elif shown == "none":
                name, ic = "Speech / no music", "speech"
            self.badge.set_state(ic, pal.lut)
            set_text(self.g_name, name)
        np_txt = e.nowplaying.text
        src = {"ai": "AI", "learned": "learned", "online": "online"}.get(g.source, "heuristic")
        if e.genre.tracker.online and g.source != "online":
            src = f"online + {src}"
        sub = np_txt + (f"   ·   {src} {g.confidence:.0%}" if g.updated else "")
        scene = d.scene_title() if music_on else ""
        self.scene_pill.set_status(scene or "", "info")
        learn_txt, learn_state = e.learner.pill_status(time.perf_counter()) if music_on else ("", "info")
        self.learn_pill.set_status(learn_txt, learn_state)
        sub = sub.strip(" ·")
        set_text(self.g_sub, self.g_sub.fontMetrics().elidedText(sub, Qt.ElideRight, max(40, self.g_sub.width())))
        if self.g_sub.toolTip() != sub:
            self.g_sub.setToolTip(sub)
        set_text(self.bpm_lbl, "— BPM" if (f.silent or f.beat_conf < 0.1) else f"{f.bpm:.0f} BPM")
        conf = "steady beat" if f.beat_conf > 0.3 else ("loose beat" if f.beat_conf > 0.15 else "no clear beat")
        sec_txt = SECTION_TXT.get(f.section, f.section)
        part = ROLE_NAMES.get(d.role, sec_txt) if d.mode != "effect" else sec_txt
        if f.silent:
            part = "Silence"
        set_text(self.sec_lbl, f"{part}  ·  {conf}")
        set_text(self.lv_lbl, f"bass {f.bass:3.0%} · mid {f.mid:3.0%} · high {f.treble:3.0%} · "
                              f"volume {f.volume:3.0%}")

        src = self.settings.get("source", "music")
        if src == "midi":
            self.badge.set_state("music", pal.lut)
            set_text(self.g_name, "MIDI controller")
            set_text(self.fx_lbl, "Played by hand")
            set_text(self.fx_desc, "The stage is dark until you play: pads, keys, wheels and knobs (Controller page)")
        elif src != "music":
            self.badge.set_state("screen" if src == "screen" else "ambient", pal.lut)
            set_text(self.g_name, "Ambient light" if src == "screen" else "Ambient light + music")
            set_text(self.fx_lbl, "Screen capture" if src == "screen" else "Screen colours x music")
            set_text(self.fx_desc, e.screen.status)
        else:
            set_text(self.fx_lbl, d.cur_name)
            set_text(self.fx_desc, EFFECTS[d.cur_name].description)
        self.scr_status.setContent(e.screen.status)
        self.pal_bar.set_lut(pal.lut)
        pn = d.pal_name
        if pn.startswith("blend:"):                     # colour-journey step
            _, pa, pb, pt = pn.split(":")
            pn = f"{palette_label(pa)} → {palette_label(pb)} ({float(pt):.0%} of the way)"
        set_text(self.pal_lbl, f"Palette: {palette_label(pn)}" + ("  (locked)" if d.lock_palette else "")
                 + (f"   ·   {d.reason}" if d.reason else ""))
        self.int_bar.set_value(f.intensity)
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
            cues = line1 + "\n" + line2
            set_text(self.theme_lbl, f"{state}\n{cues}")
        else:
            set_text(self.theme_lbl, "")

        items = [kv for kv in sorted(g.scores.items(), key=lambda kv: -kv[1])[:5] if kv[1] > 0.005] \
            if g.scores else []
        for i, ((lbl, bar, pct), (k, v)) in enumerate(zip(self.score_rows, items + [("", 0)] * (5 - len(items)))):
            set_text(lbl, GENRE_NAMES.get(k, "") if k else "")
            set_text(pct, f"{v:.0%}" if k else "")
            bar.set_value(v)
            bar.set_muted(i > 0)
            bar.setVisible(bool(k))
        if g.updated:
            en = "energetic" if g.energy > 0.25 else ("calm" if g.energy < -0.25 else "medium energy")
            va = "bright" if g.valence > 0.25 else ("dark" if g.valence < -0.25 else "neutral")
            from .genre import mood_words
            mw = mood_words(e.genre.tracker.last_moods)
            mood = (f"Mood: {en}, {va}" + (f"  ({mw})" if mw else "")) if g.genre != "none"                 else "Speech / no clear music: calm mode"
            set_text(self.mood_lbl, mood + (f"  ·  music {g.music_p:.0%}" if g.source == "ai" else ""))
            tags = [tg for tg, p in g.top_labels if p > 0.08 and tg != "Music"][:4]
            heard = ("Heard: " + ", ".join(tags)) if tags else ""
            oi = e.genre.tracker.online_info
            online = f"{oi['source']}: " + ", ".join(oi["tags"][:5]) if oi else ""
            set_text(self.tags_lbl, "\n".join(x for x in (online, heard) if x))

        # devices / status
        tg = e.targets
        if tg:
            parts = []
            for t_ in tg:
                if t_.online:
                    parts.append(f"{DOT_ON}{t_.name} · {t_.n} LEDs · {t_.host}")
                    if t_.host not in self._wled_seen:
                        self._wled_seen.add(t_.host)
                        InfoBar.success("WLED connected", f"{t_.name} · {t_.n} LEDs", parent=self,
                                        position=InfoBarPosition.TOP_RIGHT, duration=2500)
                elif t_.error:
                    parts.append(f"{DOT_OFF}{t_.host}: offline")
                else:
                    parts.append(f"{DOT_WAIT}{t_.host}: connecting")
            self.wled_card.setContent("&nbsp;&nbsp;&nbsp;&nbsp;".join(parts))
        if getattr(self, "_discovered", None) is not None:
            self._apply_discovery()
        if self._tick_n % 30 == 0 and hasattr(self, "pc_card"):
            self.pc_card.setContent(e.pclights.status.replace("PC lighting: ", "").capitalize())
        if self._tick_n % 15 == 0 and hasattr(self, "ha_card"):
            self._ha_poll()
        if self._tick_n % 60 == 0:
            self._update_strip_cards()
        c = e.genre.classifier
        prog = c.download_progress
        want = self.settings.get("genre_model", "effnet")
        if prog is not None or c.downloading:
            self.dl_bar.setValue(int((prog or 0) * 100))
            self.model_card.setContent(f"Downloading {c.downloading or want}… {(prog or 0):.0%}")
        else:
            self.dl_bar.hide()
            missing = not c.present(want)
            if missing:
                from .discogs import SPECS
                size = SPECS[want]["size_mb"] if want in SPECS else MODEL_SIZE_MB
                self.dl_btn.setText(f"Download ({size} MB)")
                self.dl_btn.show()
                self.dl_btn.setEnabled(True)
            else:
                self.dl_btn.hide()
            ms = f"  ·  {e.genre.last_ms:.0f} ms per check" if (c.available and e.genre.last_ms) else ""
            note = "  ·  selected model not downloaded yet" if missing else ""
            self.model_card.setContent((c.status if c.available else c.status + ". Using tempo/timbre heuristics")
                                       + ms + note)
        n = len(d.store)
        self.themes_card.setContent(f"{n} song{'s' if n != 1 else ''} with {'their' if n != 1 else 'its'} own light show")
        if self._tick_n % 60 == 0:
            from .learn import SongLearner
            nl = SongLearner.count()
            self.learned_card.setContent(
                f"{nl} song{'s' if nl != 1 else ''} learned  ·  automatic lag compensation: lights fire "
                f"{e.auto_lead * 1000:.0f} ms ahead (analysis 30 ms + light path - audio 30 ms)")
        sending = "streaming" if e.sending else ("handed back to WLED" if self.settings["streaming"] else "paused")
        set_text(self.foot, f"{e.fps:.0f} fps  ·  {sending}  ·  {e.status}")
        self.about_card.setContent(f"RAVE Ain't a Visualizer, Exactly  ·  version {__version__}  ·  {e.fps:.0f} fps  ·  "
                                   f"{len(EFFECTS)} effects  ·  {len(PALETTES)} palettes")


def main():
    QApplication.setHighDpiScaleFactorRoundingPolicy(Qt.HighDpiScaleFactorRoundingPolicy.PassThrough)
    app = QApplication(sys.argv)
    app.setApplicationName("RAVE")
    try:   # own taskbar identity, so Windows shows RAVE's icon instead of Python's
        import ctypes
        ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID("RAVE.LightShow")
    except Exception:
        pass
    # one RAVE at a time: a second start (e.g. the shortcut while RAVE runs from the tray)
    # just brings the running one to the front
    from PySide6.QtNetwork import QLocalServer, QLocalSocket
    import getpass
    name = f"RAVE-{getpass.getuser()}"
    probe = QLocalSocket()
    probe.connectToServer(name)
    if probe.waitForConnected(300):
        probe.write(b"show")
        probe.flush()
        probe.waitForBytesWritten(300)
        probe.disconnectFromServer()
        return
    QLocalServer.removeServer(name)                     # stale name from a crashed run
    server = QLocalServer()
    server.listen(name)

    app.setQuitOnLastWindowClosed(False)                # hidden in the tray is still running
    setTheme(Theme.AUTO)
    setThemeColor(accent_color())
    w = MainWindow()
    w.build_tray()
    server.newConnection.connect(lambda: (server.nextPendingConnection(), w.show_from_tray()))
    app.aboutToQuit.connect(w.shutdown)                 # also when Windows signs out / shuts down
    if "--tray" in sys.argv and w.tray is not None:
        pass                                            # started with Windows: quietly in the tray
    else:
        w.show()
    sys.exit(app.exec())
