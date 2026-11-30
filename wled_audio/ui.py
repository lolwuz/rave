"""Windows 11 style UI (PySide6 + Fluent widgets): Mica, Segoe UI, system accent
colour, light/dark following Windows, navigation like the Settings app.
Visuals are painted with QPainter so resizing stays smooth."""
from __future__ import annotations

import sys
import time

import numpy as np
from PySide6.QtCore import QPointF, QRectF, Qt, QTimer
from PySide6.QtGui import (QColor, QFont, QIcon, QImage, QLinearGradient, QPainter, QPainterPath, QPixmap)
from PySide6.QtGui import QAction, QActionGroup
from PySide6.QtWidgets import QApplication, QHBoxLayout, QMenu, QSizePolicy, QSystemTrayIcon, QVBoxLayout, QWidget
from qfluentwidgets import (BodyLabel, CaptionLabel, ComboBox, ExpandLayout, FluentIcon, FluentWindow, InfoBar,
                            InfoBarPosition, LineEdit, MessageBox, NavigationItemPosition, PrimaryPushButton,
                            ProgressBar, PushButton, ScrollArea, SegmentedWidget, SettingCard, SettingCardGroup,
                            SimpleCardWidget, Slider, StrongBodyLabel, SubtitleLabel, SwitchButton, Theme,
                            TitleLabel, ToolButton, isDarkTheme, setTheme, setThemeColor, themeColor)

from . import __version__
from .audio import AudioCapture
from .effects import EFFECTS
from .engine import Engine, load_settings, save_settings
from .genre import GENRE_NAMES, GENRES, MODEL_SIZE_MB
from .palettes import PALETTES
from .songmap import SongMap, fmt_time
from .theme import ROLE_NAMES
from .visualizer import VisualizerPage

SECTION_TXT = {"quiet": "Silence", "normal": "Groove", "breakdown": "Breakdown", "build": "Build-up", "drop": "Drop"}
GENRE_EMOJI = {"edm": "🎛️", "hiphop": "🎤", "pop": "✨", "rock": "🎸", "metal": "🤘", "chill": "🌊",
               "classical": "🎻", "jazz": "🎷", "acoustic": "🪕", "latin": "🌴", "none": "💤"}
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


def set_text(label, text: str):
    if label.text() != text:
        label.setText(text)


def app_icon() -> QIcon:
    pm = QPixmap(64, 64)
    pm.fill(Qt.transparent)
    p = QPainter(pm)
    p.setRenderHint(QPainter.Antialiasing)
    g = QLinearGradient(0, 0, 64, 64)
    g.setColorAt(0, QColor("#4f8cff"))
    g.setColorAt(1, QColor("#c84bff"))
    p.setBrush(g)
    p.setPen(Qt.NoPen)
    p.drawRoundedRect(4, 4, 56, 56, 14, 14)
    for i, c in enumerate(("#ffffff", "#ffe066", "#7cf5ff")):
        p.setBrush(QColor(c))
        p.drawEllipse(QPointF(18 + i * 14, 32 + (i % 2) * -8 + 4), 5, 5)
    p.end()
    return QIcon(pm)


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
        rc = cw * 0.34
        self.core = np.clip(rc + 0.8 - d, 0, 1)                  # anti-aliased disc
        self.glow = np.exp(-0.5 * (d / (cw * 0.62)) ** 2) * 0.55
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
        for i in range(n):
            sl = slice(i * cw, i * cw + 3 * cw)
            if lum[i] > 0.03:
                g = self.glow * lum[i]
                rgb[:, sl] += (self.core + g)[..., None] * col[i]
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

    def paintEvent(self, e):
        top = getattr(self, "top", None)
        if top is not None:                    # two strips: the truss row above the floor row
            p = QPainter(self)
            p.setRenderHint(QPainter.SmoothPixmapTransform)
            w, h = self.width(), self.height()
            rh = (h - 6) / 2
            for row, fr in enumerate((top, self.frame)):
                img = self._render(fr)
                n = len(fr)
                scale = min((w - 8) / (n * self.CW), rh / self.CH * 1.15)
                tw, th = img.width() * scale, img.height() * scale
                x0 = (w - n * self.CW * scale) / 2 - self.CW * scale
                y0 = row * (rh + 6) + (rh - th) / 2
                p.drawImage(QRectF(x0, y0, tw, th), img)
            return
        img = self._render()
        p = QPainter(self)
        p.setRenderHint(QPainter.SmoothPixmapTransform)
        n = len(self.frame)
        w, h = self.width(), self.height()
        scale = min((w - 8) / (n * self.CW), h / self.CH * 1.15)
        tw, th = img.width() * scale, img.height() * scale
        x0 = (w - n * self.CW * scale) / 2 - self.CW * scale     # image has one spare cell each side
        p.drawImage(QRectF(x0, (h - th) / 2, tw, th), img)


class Spectrum(QWidget):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.bands = np.zeros(24)
        self.colors = [QColor(themeColor())] * 24
        self.beat = self.kick = 0.0
        self._bg = None
        self._bg_key = None
        self._font = QFont("Segoe UI Variable Small", 8)
        self.setMinimumHeight(150)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)

    def set_data(self, bands, colors, beat: bool, kick: bool):
        self.bands = bands
        self.colors = colors
        self.beat = 1.0 if beat else self.beat * 0.82
        self.kick = 1.0 if kick else self.kick * 0.82
        self.update()

    def paintEvent(self, e):
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        p.setPen(Qt.NoPen)
        w, h = self.width(), self.height()
        nb = len(self.bands)
        right = 46
        bw = (w - right) / nb
        key = (w, h, nb, isDarkTheme(), self.devicePixelRatioF())
        if self._bg_key != key:          # static background (tracks + labels) drawn once per size
            dpr = self.devicePixelRatioF()
            self._bg = QPixmap(int(w * dpr), int(h * dpr))
            self._bg.setDevicePixelRatio(dpr)
            self._bg.fill(Qt.transparent)
            bp = QPainter(self._bg)
            bp.setRenderHint(QPainter.Antialiasing)
            bp.setPen(Qt.NoPen)
            bp.setBrush(QColor(255, 255, 255, 12) if isDarkTheme() else QColor(0, 0, 0, 14))
            for i in range(nb):
                bp.drawRoundedRect(QRectF(i * bw + 2, 4, bw - 4, h - 8), 3, 3)
            bp.setFont(self._font)
            bp.setPen(QColor(150, 150, 150))
            for k, label in enumerate(("beat", "kick")):
                bp.drawText(QRectF(w - right / 2 - 22, 24 + k * 40, 44, 14), Qt.AlignCenter, label)
            bp.end()
            self._bg_key = key
        p.drawPixmap(0, 0, self._bg)
        for i, v in enumerate(self.bands):
            x = i * bw + 2
            bh = max(2.0, float(v) * (h - 8))
            c = QColor(self.colors[i])
            c.setAlpha(int(110 + 145 * float(v)))
            p.setBrush(c)
            p.drawRoundedRect(QRectF(x, h - 4 - bh, bw - 4, bh), 3, 3)
        # beat / kick lamps
        dim = QColor(128, 128, 128, 70)
        for k, (val, base, label) in enumerate(((self.beat, themeColor(), "beat"),
                                                (self.kick, QColor("#ff8a3d"), "kick"))):
            cx, cy = w - right / 2, 14 + k * 40
            c = QColor(base)
            c.setAlpha(int(70 + 185 * val))
            p.setBrush(c if val > 0.05 else dim)
            p.drawEllipse(QPointF(cx, cy), 8, 8)


class PaletteBar(QWidget):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.lut = np.zeros((256, 3), np.float32)
        self.setFixedHeight(10)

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
        path = QPainterPath()
        path.addRoundedRect(QRectF(0, 0, self.width(), self.height()), 5, 5)
        p.fillPath(path, g)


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

    def paintEvent(self, e):
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        p.setPen(Qt.NoPen)
        w, h = self.width(), self.height()
        p.setBrush(QColor(255, 255, 255, 30) if isDarkTheme() else QColor(0, 0, 0, 30))
        p.drawRoundedRect(QRectF(0, h / 2 - 1, w, 2), 1, 1)
        if self.v > 0:
            p.setBrush(themeColor())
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
    """Emoji on an accent-tinted rounded tile, like Windows 11 app headers."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.text = "💤"
        self.setFixedSize(60, 60)

    def set_text(self, t):
        if t != self.text:
            self.text = t
            self.update()

    def paintEvent(self, e):
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        c = QColor(themeColor())
        c.setAlpha(46)
        p.setBrush(c)
        p.setPen(Qt.NoPen)
        p.drawRoundedRect(QRectF(0, 0, 60, 60), 12, 12)
        p.setFont(QFont("Segoe UI Emoji", 22))
        p.setPen(QColor(255, 255, 255) if isDarkTheme() else QColor(0, 0, 0))
        p.drawText(QRectF(0, 0, 60, 60), Qt.AlignCenter, self.text)


# =============================================================================== helpers
class Card(SimpleCardWidget):
    def __init__(self, title: str | None = None, parent=None, spacing=8):
        super().__init__(parent)
        self.box = QVBoxLayout(self)
        self.box.setContentsMargins(20, 16, 20, 16)
        self.box.setSpacing(spacing)
        if title:
            self.title = StrongBodyLabel(title, self)
            self.box.addWidget(self.title)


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
            self.vbox.addWidget(TitleLabel(title, self.view))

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


# =============================================================================== window
class MainWindow(FluentWindow):
    def __init__(self):
        super().__init__()
        self.settings = load_settings()
        # RAVE starts with the screen ambient light on (keeps "Both" if that was chosen)
        self.settings["streaming"] = True
        if self.settings.get("source") != "both":
            self.settings["source"] = "screen"
        self.engine = Engine(self.settings)
        self.devices = []
        self._tick_n = 0
        self._wled_seen = set()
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
        self._build_home()
        self._build_devices()
        self._build_lights()
        self._build_settings()
        self._build_screen()

        self.addSubInterface(self.home, FluentIcon.HOME, "Now playing")
        self.addSubInterface(self.vis_page, FluentIcon.VIEW, "Visualizer")
        self.addSubInterface(self.lights_page, FluentIcon.PALETTE, "Lights")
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
        self.vis_page.attach(self.engine.vis_frames)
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
        self.g_name = TitleLabel("Waiting for music…", head)
        self.g_sub = CaptionLabel("", head)
        # long now-playing lines must not force the page wider than the window: elide instead
        self.g_sub.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Preferred)
        self.g_sub.setMinimumWidth(0)
        col.addStretch(1)
        col.addWidget(self.g_name)
        col.addWidget(self.g_sub)
        col.addStretch(1)
        row.addLayout(col, 1)
        rc = QVBoxLayout()
        rc.setSpacing(2)
        self.bpm_lbl = TitleLabel("— BPM", head)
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
        sep.setStyleSheet("background: rgba(128,128,128,0.18)")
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
        self.map_lbl = CaptionLabel("", smc)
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
        self.fx_lbl = SubtitleLabel("", now)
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
        for _ in range(5):
            r = QHBoxLayout()
            lbl = BodyLabel("", sty)
            lbl.setFixedWidth(210)
            bar = MiniBar(sty)
            r.addWidget(lbl)
            r.addWidget(bar, 1)
            sty.box.addLayout(r)
            self.score_rows.append((lbl, bar))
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
        self.lv_lbl = CaptionLabel("", spec)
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
        if seg is not None and seg.currentRouteKey() != src:
            seg.setCurrentItem(src)
        self.q_mode.setVisible(src != "screen")
        self._sync_power()

    # ---- title-bar selector: Screen / Music / Off
    def _build_power(self):
        self.power = SegmentedWidget(self.titleBar)
        tips = {"screen": "Ambient light from the bottom of your screen",
                "music": "Music light show",
                "off": "Stop sending; WLED goes back to its own state"}
        for key, text in (("screen", "Screen"), ("music", "Music"), ("off", "Off")):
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
            if key == "music":
                self._set_source("music")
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
            key = "music" if self.settings.get("source") == "music" else "screen"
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
        self.pos_keys = ["bottom", "top", "mirror"]
        self.pos_names = ["Bottom · stage floor", "Top · truss above", "Mirror · same as bottom"]
        self.strip_cards = []
        for _ in range(4):
            cb = ComboBox(pg.view)
            cb.addItems(self.pos_names)
            cb.setMinimumWidth(230)
            card = card_with("ALIGNMENT", "Strip", "", cb)
            cb.currentIndexChanged.connect(lambda i, c=card: self._set_position(c, i))
            card.combo, card.host = cb, None
            g.addSettingCard(card)
            card.hide()
            self.strip_cards.append(card)
        self.p_stream = SwitchButton(pg.view)
        self.p_stream.setChecked(bool(self.settings["streaming"]))
        self.p_stream.checkedChanged.connect(self._set_stream)
        g.addSettingCard(card_with("PLAY", "Stream to WLED", "Send the light show to the strip", self.p_stream))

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
        self.dev_combo.addItems([d.label for d in self.devices] or ["No audio devices found"])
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
        for key, text in (("screen", "Screen"), ("music", "Music"), ("off", "Off")):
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
        key = "off" if not self.settings.get("streaming", True) else \
            ("music" if self.settings.get("source") == "music" else "screen")
        self.tray_modes[key].setChecked(True)
        self.tray.setToolTip(f"RAVE · {dict(screen='Screen light', music='Music light show', off='Off')[key]}")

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
        if not resizing and self._tick_n % 6 == 0:   # text at ~10 Hz keeps the layout calm
            self._refresh_text(f, pal)

    def _refresh_map(self, f):
        e = self.engine
        d = e.director
        lr = e.learner
        song = lr.song
        m = self.songmap
        if self.settings.get("source", "music") == "screen":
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
                set_text(self.map_lbl, "🧠 recording")
            elif getattr(lr, "analyzing", 0):
                m.set_placeholder("Analysing the last song…", "Finding its beat grid, parts, drops and movements")
                set_text(self.map_lbl, "🧠 analysing")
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
        info = f"{len(song.sections)} parts  ·  {len(song.movements)} movements"
        if len(song.drops):
            info += f"  ·  {len(song.drops)} drop{'s' if len(song.drops) != 1 else ''}"
        where = f"{fmt_time(pos)} / {fmt_time(song.end)}" if pos is not None else "finding the position…"
        set_text(self.map_lbl, f"{info}   ·   {where}")

    def _refresh_text(self, f, pal):
        e = self.engine
        d = e.director
        g = e.genre.tracker.result
        shown = d.genre if d.mode != "effect" else g.genre
        if f.silent:
            self.badge.set_text("💤")
            set_text(self.g_name, "Waiting for music…")
        else:
            name = GENRE_NAMES.get(shown, shown)
            em = GENRE_EMOJI.get(shown, "🎵")
            if d.mode == "genre":
                name += "  (locked)"
            elif shown == "none" and g.updated == 0:
                name, em = "Listening…", "🎧"
            elif shown == "none":
                name, em = "Speech / no music", "🎙️"
            self.badge.set_text(em)
            set_text(self.g_name, name)
        np_txt = e.nowplaying.text
        src = {"ai": "AI", "learned": "learned", "online": "online"}.get(g.source, "heuristic")
        if e.genre.tracker.online and g.source != "online":
            src = f"online + {src}"
        sub = (f"♪  {np_txt}" if np_txt else "") + (f"   ·   {src} {g.confidence:.0%}" if g.updated else "")
        scene = d.scene_title()
        if scene and self.settings.get("source", "music") != "screen":
            sub += f"   ·   🎬 {scene}"
        learn_txt = e.learner.describe(time.perf_counter())
        if learn_txt and self.settings.get("source", "music") != "screen":
            sub += f"   ·   {learn_txt}"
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
        set_text(self.lv_lbl, f"bass {f.bass:.0%}   ·   mid {f.mid:.0%}   ·   high {f.treble:.0%}   ·   "
                              f"volume {f.volume:.0%}")

        src = self.settings.get("source", "music")
        if src != "music":
            self.badge.set_text("\U0001F5A5" if src == "screen" else "\u2728")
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
            pn = f"{pa} → {pb} ({float(pt):.0%} of the way)"
        set_text(self.pal_lbl, f"Palette: {pn.replace('_', ' ')}" + ("  (locked)" if d.lock_palette else "")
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
            set_text(self.theme_lbl, f"🎬  {state}\n{cues}")
        else:
            set_text(self.theme_lbl, "")

        items = [kv for kv in sorted(g.scores.items(), key=lambda kv: -kv[1])[:5] if kv[1] > 0.005] \
            if g.scores else []
        for (lbl, bar), (k, v) in zip(self.score_rows, items + [("", 0)] * (5 - len(items))):
            set_text(lbl, f"{GENRE_EMOJI.get(k, '')}  {GENRE_NAMES.get(k, '')}" if k else "")
            bar.set_value(v)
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
                    parts.append(f"● {t_.name} · {t_.n} LEDs · {t_.host}")
                    if t_.host not in self._wled_seen:
                        self._wled_seen.add(t_.host)
                        InfoBar.success("WLED connected", f"{t_.name} · {t_.n} LEDs", parent=self,
                                        position=InfoBarPosition.TOP_RIGHT, duration=2500)
                elif t_.error:
                    parts.append(f"○ {t_.host}: offline")
                else:
                    parts.append(f"… {t_.host}")
            self.wled_card.setContent("   ".join(parts))
        if getattr(self, "_discovered", None) is not None:
            self._apply_discovery()
        if self._tick_n % 30 == 0 and hasattr(self, "pc_card"):
            self.pc_card.setContent(e.pclights.status.replace("PC lighting: ", "").capitalize())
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
