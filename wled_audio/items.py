"""The painted views of the UI, as Qt Quick items.

Each one is a QQuickPaintedItem that QML places and sizes (`import Rave`); the bridge
(bridge.py) finds the live ones through `each(kind)` and hands them their data from the UI
timer. Everything else on the pages is plain QML.

  LedStrip      the strip as glowing LEDs in a frosted channel
  Spectrum      frequency bands as an LED dot matrix, with beat / kick lamps
  PaletteBar    the current palette as a thin gradient
  BandPreview   what the screen capture sees, and the LED colours it gives
  Badge         the header tile: palette gradient with a genre icon
  SongMap       the learned light show of the song as a timeline
  StripLayout   where the strips hang around the screen (drag them)
  ControllerView  the picture of the MIDI controller
"""
from __future__ import annotations

import weakref

import numpy as np
from PySide6.QtCore import QPointF, QRect, QRectF, Qt
from PySide6.QtGui import (QColor, QFontMetricsF, QImage, QLinearGradient, QPainter, QPainterPath, QPen,
                           QPixmap, QRadialGradient, QTransform)
from PySide6.QtQml import qmlRegisterType
from PySide6.QtQuick import QQuickPaintedItem
from PySide6.QtWidgets import QToolTip

from .fonts import num_font
from .icons import icon_pixmap
from .palettes import CHROMA_COLORS, label, resolve
from .style import accent, is_dark, ui_font
from .theme import ROLE_NAMES

backend = None                      # the bridge (set by bridge.Backend): the items call back into it
_live: dict[str, weakref.WeakSet] = {}


def each(kind: str):
    """The living items of a kind that are on screen."""
    return [it for it in list(_live.get(kind, ())) if it.isVisible() and it.width() > 0]


class Painted(QQuickPaintedItem):
    KIND = ""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setAntialiasing(True)
        _live.setdefault(self.KIND, weakref.WeakSet()).add(self)

    def dpr(self) -> float:
        w = self.window()
        return float(w.effectiveDevicePixelRatio()) if w is not None else 1.0


def _ink(alpha: int) -> QColor:
    return QColor(255, 255, 255, alpha) if is_dark() else QColor(0, 0, 0, alpha)


# =============================================================================== LED strip
class LedStrip(Painted):
    """The strip is rendered as one RGBA image with numpy (LED cores plus a soft glow) and
    drawn with a single scaled blit, which is cheap even at high DPI."""
    KIND = "strip"
    CW, CH = 24, 40          # cell size of one LED in the source image
    CH_PAD = 0.45            # channel end cap beyond the first / last LED's cell, in LED cells

    def __init__(self, parent=None):
        super().__init__(parent)
        self.frame = np.zeros((60, 3), np.uint8)
        self.top = None
        self._rows = 1
        self._bufs = []
        self.setImplicitHeight(46)
        cw, ch = self.CW, self.CH
        y, x = np.mgrid[0:ch, 0:3 * cw].astype(np.float32)
        d = np.hypot(x - 1.5 * cw + 0.5, y - ch / 2 + 0.5)
        rc = cw * 0.3
        self.core = np.clip(rc + 0.8 - d, 0, 1).astype(np.float32)                 # anti-aliased disc
        self.hot = (np.clip(rc * 0.4 + 0.8 - d, 0, 1) * 0.35).astype(np.float32)   # white-hot centre of a lit LED
        self.glow = (np.exp(-0.5 * (d / (cw * 0.5)) ** 2) * 0.3).astype(np.float32)
        # light spilling sideways into the frosted channel: a vertical profile and a
        # horizontal blur kernel, applied to the LED colours in _render
        yy = np.arange(ch, dtype=np.float32) - ch / 2 + 0.5
        self.vprof = np.exp(-0.5 * (yy / (ch * 0.26)) ** 2).astype(np.float32) * 0.16
        kx = np.arange(-3 * cw, 3 * cw + 1, dtype=np.float32)
        self.kern = np.exp(-0.5 * (kx / (1.1 * cw)) ** 2)
        self.kern /= self.kern.sum() / cw * 1.0
        self.kern = self.kern.astype(np.float32)

    def set_frame(self, frame, top=None):
        self.frame = frame
        rows = 2 if top is not None else 1
        if rows != self._rows:
            self._rows = rows
            self.setImplicitHeight(46 * rows + (6 if rows > 1 else 0))
        self.top = top
        self.update()

    def _splat(self, kernel: np.ndarray, amp: np.ndarray) -> np.ndarray:
        """The kernel (3 cells wide) once per LED, scaled by that LED's amp, all LEDs at once.
        A cell of the picture gets the left third of its own LED's kernel, the middle third
        of the LED before it and the right third of the one before that."""
        cw, ch = self.CW, self.CH
        n = len(amp)
        rgb = amp.ndim == 2
        out = np.zeros((ch, n + 2, cw, 3) if rgb else (ch, n + 2, cw), np.float32)
        for k in range(3):
            part = kernel[:, k * cw:(k + 1) * cw]
            if rgb:
                out[:, k:k + n] += part[:, None, :, None] * amp[None, :, None, :]
            else:
                out[:, k:k + n] += part[:, None, :] * amp[None, :, None]
        return out.reshape((ch, (n + 2) * cw, 3) if rgb else (ch, (n + 2) * cw))

    def _render(self, frame) -> QImage:
        n = len(frame)
        cw, ch = self.CW, self.CH
        W = (n + 2) * cw
        col = frame.astype(np.float32) / 255.0
        lum = col.max(axis=1)
        lit = lum > 0.03
        dark = is_dark()
        off_rgb = 1.0 if dark else 0.0
        off_a = 0.09 if dark else 0.11
        # diffuse spill: LED colours as pixel columns, blurred along the strip
        cols = np.zeros((W, 3), np.float32)
        cols[cw + cw // 2: cw + cw // 2 + n * cw: cw] = np.where(lit[:, None], col, 0)
        spill = np.stack([np.convolve(cols[:, c], self.kern, mode="same") for c in range(3)], axis=1)
        spill = np.clip(spill, 0, 1) * self.vprof[:, None, None]
        rgb = spill
        a = spill.max(axis=2)
        lum_lit = np.where(lit, lum, 0.0).astype(np.float32)
        rgb = rgb + self._splat(self.core, np.where(lit[:, None], col, off_a * off_rgb).astype(np.float32))
        rgb += self._splat(self.glow, (col * lum_lit[:, None]).astype(np.float32))
        rgb += self._splat(self.hot, lum_lit)[..., None]
        a = a + self._splat(self.core, np.where(lit, 1.0, off_a).astype(np.float32))
        a += self._splat(self.glow, lum_lit)
        a = np.clip(a, 0, 1)
        rgb = np.minimum(rgb, a[..., None])                      # premultiplied
        buf = np.empty((ch, W, 4), np.uint8)
        buf[..., :3] = (rgb * 255).astype(np.uint8)
        buf[..., 3] = (a * 255).astype(np.uint8)
        buf = np.ascontiguousarray(buf)
        self._bufs.append(buf)                                   # keep alive for the QImage
        return QImage(buf.data, W, ch, W * 4, QImage.Format.Format_RGBA8888_Premultiplied)

    def _scale(self, n: int, w: float, h: float) -> float:
        """Fits the whole channel (end caps included) in w x h."""
        return min((w - 2) / ((n + 2 * self.CH_PAD) * self.CW), h / self.CH * 1.15)

    def _draw_strip(self, p: QPainter, img: QImage, n: int, cx: float, y0: float, scale: float):
        """One strip inside its frosted diffuser channel, centred on cx. The LED light is
        clipped to the channel, and the border is drawn last so it stays crisp on top."""
        dark = is_dark()
        cell = self.CW * scale
        tw, th = img.width() * scale, img.height() * scale
        ch_h = th * 0.78
        ch_w = (n + 2 * self.CH_PAD) * cell
        r = QRectF(cx - ch_w / 2, y0 + (th - ch_h) / 2, ch_w, ch_h)
        x0 = cx - n * cell / 2 - cell                          # the image has one spare cell each side
        rad = r.height() / 2
        path = QPainterPath()
        path.addRoundedRect(r, rad, rad)
        p.fillPath(path, QColor(0, 0, 0, 60) if dark else QColor(0, 0, 0, 10))
        p.save()
        p.setClipPath(path)
        p.drawImage(QRectF(x0, y0, tw, th), img)
        p.restore()
        edge = QLinearGradient(0, r.top(), 0, r.bottom())
        edge.setColorAt(0, QColor(0, 0, 0, 40) if dark else QColor(0, 0, 0, 22))
        edge.setColorAt(1, QColor(255, 255, 255, 24) if dark else QColor(255, 255, 255, 220))
        p.setPen(QPen(edge, 1))
        p.setBrush(Qt.BrushStyle.NoBrush)
        p.drawPath(path)

    def paint(self, p: QPainter):
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        p.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform)
        w, h = self.width(), self.height()
        self._bufs = []
        if self.top is not None:               # two strips: the truss row above the floor row
            rh = (h - 6) / 2
            for row, fr in enumerate((self.top, self.frame)):
                img = self._render(fr)
                n = len(fr)
                scale = self._scale(n, w, rh)
                y0 = row * (rh + 6) + (rh - img.height() * scale) / 2
                self._draw_strip(p, img, n, w / 2, y0, scale)
            return
        img = self._render(self.frame)
        n = len(self.frame)
        scale = self._scale(n, w, h)
        self._draw_strip(p, img, n, w / 2, (h - img.height() * scale) / 2, scale)


# =============================================================================== spectrum
class Spectrum(Painted):
    """Frequency bands as an LED dot matrix: each band lights a column of dots from the bottom
    up in its palette colour, the top dot glows, a dim dot marks the slowly falling peak, and
    two lamps on the right flash on the beat and the kick. The unlit grid is drawn once per size."""
    KIND = "spectrum"
    RIGHT = 54
    CELL, GAP = 9.0, 3.0            # target dot height and the space between dots (px)
    OFF = QColor("#17171d")
    CARD = QColor("#111116")        # Theme.cardFill: the spectrum sits on a card

    def __init__(self, parent=None):
        super().__init__(parent)
        self.bands = np.zeros(24)
        self.peaks = np.zeros(24)
        self.colors = [accent()] * 24
        self.beat = self.kick = 0.0
        self._bg = self._mask = None
        self._halos: dict = {}
        self._bg_key = None
        self._font = num_font(7.5)
        self.setImplicitHeight(150)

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

    def _grid(self, w: float, h: float, nb: int):
        """Columns per band, rows, dot size and the dot rectangles' origin."""
        gap = self.GAP
        area = w - self.RIGHT
        bw = area / max(1, nb)
        sub = max(1, int(bw // 18))                        # two dot columns per band on a normal window
        cols = nb * sub
        dw = (area - (cols - 1) * gap - 6) / cols
        rows = max(5, int((h + gap) // (self.CELL + gap)))
        dh = (h - (rows - 1) * gap) / rows
        return sub, rows, dw, dh

    def _halo(self, c: QColor, col_w: float, dpr: float) -> QPixmap:
        """A soft glow in a colour, drawn once per colour and size (a gradient per frame is slow)."""
        key = (c.rgb() & 0xF8F8F8, round(col_w, 1), dpr)
        pm = self._halos.get(key)
        if pm is None:
            if len(self._halos) > 400:
                self._halos.clear()
            rw, rh = col_w * 0.6, col_w * 0.42
            pm = self._pixmap(2 * rw, 2 * rh, dpr)
            q = QPainter(pm)
            q.setRenderHint(QPainter.RenderHint.Antialiasing)
            q.setPen(Qt.PenStyle.NoPen)
            g = QRadialGradient(QPointF(rw, rh), rw)
            hc = QColor(c)
            hc.setAlpha(80)
            g.setColorAt(0, hc)
            hc.setAlpha(0)
            g.setColorAt(1, hc)
            q.setBrush(g)
            q.drawEllipse(QPointF(rw, rh), rw, rh)
            q.end()
            self._halos[key] = pm
        return pm

    def _pixmap(self, w, h, dpr) -> QPixmap:
        pm = QPixmap(max(1, int(w * dpr)), max(1, int(h * dpr)))
        pm.setDevicePixelRatio(dpr)
        pm.fill(Qt.GlobalColor.transparent)
        return pm

    def paint(self, p: QPainter):
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        p.setPen(Qt.PenStyle.NoPen)
        w, h = self.width(), self.height()
        nb = len(self.bands)
        sub, rows, dw, dh = self._grid(w, h, nb)
        gap = self.GAP
        rad = min(3.0, dh / 2.5)
        dpr = self.dpr()
        key = (w, h, nb, dpr)
        if self._bg_key != key:
            # two layers, once per size: the unlit dots (under the light) and a mask in the card's
            # colour with a hole per dot (over it), which cuts each lit column into dots
            self._bg = self._pixmap(w, h, dpr)
            self._mask = self._pixmap(w, h, dpr)
            bp, mp = QPainter(self._bg), QPainter(self._mask)
            for q in (bp, mp):
                q.setRenderHint(QPainter.RenderHint.Antialiasing)
                q.setPen(Qt.PenStyle.NoPen)
            mp.fillRect(QRectF(0, 0, nb * sub * (dw + gap), h), self.CARD)
            mp.setCompositionMode(QPainter.CompositionMode.CompositionMode_Clear)
            bp.setBrush(self.OFF)
            mp.setBrush(Qt.GlobalColor.black)
            for c in range(nb * sub):
                for r in range(rows):
                    cell = QRectF(c * (dw + gap), r * (dh + gap), dw, dh)
                    bp.drawRoundedRect(cell, rad, rad)
                    mp.drawRoundedRect(cell, rad, rad)
            mp.end()
            bp.setFont(self._font)
            bp.setPen(QColor(139, 139, 150))
            for k, text in enumerate(("BEAT", "KICK")):
                bp.drawText(QRectF(w - self.RIGHT / 2 - 24, 28 + k * 46, 48, 14), Qt.AlignmentFlag.AlignCenter, text)
            bp.end()
            self._bg_key = key
        p.drawPixmap(0, 0, self._bg)

        def y_of(r):                     # r counts from the bottom
            return h - (r + 1) * dh - r * gap

        col_w = sub * (dw + gap)
        tops = []
        for i, v in enumerate(self.bands):
            lit = int(round(min(1.0, max(0.0, float(v))) * rows))
            pk = int(round(min(1.0, float(self.peaks[i])) * rows)) - 1
            c = QColor(self.colors[i])
            x = i * col_w
            if lit > 0:                  # the lit dots: one block, brighter towards the top
                y0 = y_of(lit - 1)
                g = QLinearGradient(0, y0, 0, h)
                g.setColorAt(0, c)
                c2 = QColor(c)
                c2.setAlpha(150)
                g.setColorAt(1, c2)
                p.setBrush(g)
                p.drawRect(QRectF(x, y0, col_w - gap, h - y0))
                tops.append((x + (col_w - gap) / 2, y0 + dh / 2, c))
            if pk >= lit and pk > 0:     # the falling peak: a dim row
                c3 = QColor(c)
                c3.setAlpha(110)
                p.setBrush(c3)
                p.drawRect(QRectF(x, y_of(pk), col_w - gap, dh))
        p.drawPixmap(0, 0, self._mask)
        for cx, cy, c in tops:           # the top row glows past the grid
            halo = self._halo(c, col_w, dpr)
            p.drawPixmap(QPointF(cx - col_w * 0.6, cy - col_w * 0.42), halo)
        # beat / kick lamps
        for k, (val, base_c) in enumerate(((self.beat, accent()), (self.kick, QColor("#ff8a3d")))):
            cx, cy = w - self.RIGHT / 2, 16 + k * 46
            if val > 0.05:
                halo = QRadialGradient(QPointF(cx, cy), 16)
                hc = QColor(base_c)
                hc.setAlpha(int(120 * val))
                halo.setColorAt(0, hc)
                hc.setAlpha(0)
                halo.setColorAt(1, hc)
                p.setBrush(halo)
                p.drawEllipse(QPointF(cx, cy), 16, 16)
            c = QColor(base_c)
            c.setAlpha(int(60 + 195 * val))
            p.setBrush(c if val > 0.05 else self.OFF)
            p.drawEllipse(QPointF(cx, cy), 6.5, 6.5)


# =============================================================================== small ones
def _lut_gradient(lut, x0: float, x1: float) -> QLinearGradient:
    g = QLinearGradient(x0, 0, x1, 0)
    for i in list(range(0, 256, 16)) + [255]:
        c = lut[i] * 255
        g.setColorAt(i / 255, QColor(int(c[0]), int(c[1]), int(c[2])))
    return g


class PaletteBar(Painted):
    KIND = "palette"

    def __init__(self, parent=None):
        super().__init__(parent)
        self.lut = np.zeros((256, 3), np.float32)
        self.setImplicitHeight(8)

    def set_lut(self, lut):
        if not np.array_equal(lut, self.lut):
            self.lut = lut.copy()
            self.update()

    def paint(self, p: QPainter):
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        r = QRectF(0.5, 0.5, self.width() - 1, self.height() - 1)
        path = QPainterPath()
        path.addRoundedRect(r, r.height() / 2, r.height() / 2)
        p.fillPath(path, _lut_gradient(self.lut, 0, self.width()))
        p.setPen(QPen(QColor(255, 255, 255, 50), 1))
        p.setBrush(Qt.BrushStyle.NoBrush)
        p.drawPath(path)


class BandPreview(Painted):
    """What the screen capture sees: the sampled bottom band, the LED zones over it, and
    the resulting LED colours underneath."""
    KIND = "band"

    def __init__(self, parent=None):
        super().__init__(parent)
        self.band = None
        self.leds = None
        self.h0, self.h1, self.rev = 0.0, 1.0, False
        self._img_buf = None
        self.setImplicitHeight(110)

    def set_data(self, band, leds, h0, h1, rev):
        self.band, self.leds, self.h0, self.h1, self.rev = band, leds, h0, h1, rev
        self.update()

    def paint(self, p: QPainter):
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        w, h = self.width(), self.height()
        bh = h * 0.55
        frame = _ink(40)
        path = QPainterPath()
        path.addRoundedRect(QRectF(0, 0, w, bh), 6, 6)
        if self.band is not None and len(self.band):
            b = (np.clip(self.band, 0, 1) * 255).astype(np.uint8)
            img = np.ascontiguousarray(np.repeat(b[None, :, :], 2, axis=0))
            self._img_buf = img
            q = QImage(img.data, img.shape[1], 2, img.shape[1] * 3, QImage.Format.Format_RGB888)
            p.save()
            p.setClipPath(path)
            p.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform)
            p.drawImage(QRectF(0, 0, w, bh), q)
            # dim the parts of the screen the strip does not cover
            p.fillRect(QRectF(0, 0, w * self.h0, bh), QColor(0, 0, 0, 150))
            p.fillRect(QRectF(w * self.h1, 0, w * (1 - self.h1), bh), QColor(0, 0, 0, 150))
            p.restore()
        p.setPen(frame)
        p.setBrush(Qt.BrushStyle.NoBrush)
        p.drawPath(path)
        if self.leds is not None and len(self.leds):
            n = len(self.leds)
            x0, x1 = w * self.h0, w * self.h1
            zw = (x1 - x0) / n
            p.setPen(QColor(255, 255, 255, 50))
            for i in range(1, n):
                x = x0 + i * zw
                p.drawLine(QPointF(x, bh - 8), QPointF(x, bh))
            p.setPen(Qt.PenStyle.NoPen)
            leds = self.leds[::-1] if self.rev else self.leds
            for i, c in enumerate(leds):
                c = np.clip(c, 0, 1) * 255
                p.setBrush(QColor(int(c[0]), int(c[1]), int(c[2])))
                p.drawRoundedRect(QRectF(x0 + i * zw + 1, bh + 10, max(1.0, zw - 2), h - bh - 12), 3, 3)


class Badge(Painted):
    """Header tile: the current palette as a soft glass gradient, with one monochrome icon
    on top (genre, listening, screen...)."""
    KIND = "badge"
    S = 60

    def __init__(self, parent=None):
        super().__init__(parent)
        self.icon, self.lut = "none", None
        self.setImplicitWidth(self.S)
        self.setImplicitHeight(self.S)

    def set_state(self, icon_name: str, lut=None):
        """lut None: neutral tile (silence)."""
        if lut is not None:
            lut = lut[::32].copy()
        same_lut = (lut is None and self.lut is None) or (
            lut is not None and self.lut is not None and np.allclose(lut, self.lut, atol=0.01))
        if icon_name != self.icon or not same_lut:
            self.icon, self.lut = icon_name, lut
            self.update()

    def paint(self, p: QPainter):
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        dark = is_dark()
        S = self.S
        r = QRectF(0.5, 0.5, S - 1, S - 1)
        path = QPainterPath()
        path.addRoundedRect(r, 12, 12)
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
        p.setBrush(Qt.BrushStyle.NoBrush)
        p.drawPath(path)
        sz = 26
        p.drawPixmap(int((S - sz) / 2), int((S - sz) / 2), icon_pixmap(self.icon, sz, ink, self.dpr()))


# =============================================================================== song map
ROLE_COLORS = {"intro": "#8f9bb3", "verse": "#5b9dff", "chorus": "#b47cff", "breakdown": "#2fbfc9",
               "build": "#ffaa3b", "drop": "#ff4f7b"}
SHORT_ROLE = {"breakdown": "Break", "build": "Build"}

# vertical layout (px)
Y_MARK, H_MARK = 0, 13          # drop markers
Y_SEC, H_SEC = 15, 22           # song parts
Y_MOV, H_MOV = 41, 30           # movement colour bands
Y_ACC, H_ACC = 74, 6            # accent ticks
Y_AXIS, H_AXIS = 83, 15         # time labels
MAP_HEIGHT = Y_AXIS + H_AXIS


def fmt_time(t: float) -> str:
    m, s = divmod(int(max(0.0, t)), 60)
    return f"{m}:{s:02d}"


class SongTimeline:
    """Static artwork shared by Now playing and the visualizer. Only the playhead moves."""
    OVERLAY_SIZE = (2400, 104)   # 1200 x 52 logical pixels at 2x
    PAD = 12

    def __init__(self, song, specs: dict, fallback: str):
        self.song, self.specs, self.fallback = song, specs, fallback
        self._luts: dict = {}

    def span(self):
        s = self.song
        return s.pos0, max(s.pos0 + 1.0, s.end)

    def fraction(self, t):
        a, b = self.span()
        return (t - a) / (b - a)

    def overlay_x(self, t):
        if t is None:
            return -1.0
        pad = self.PAD / (self.OVERLAY_SIZE[0] / 2)
        return pad + min(1.0, max(0.0, self.fraction(t))) * (1 - 2 * pad)

    def _lut(self, group):
        spec = self.specs.get(str(group)) or self.fallback
        if spec not in self._luts:
            try:
                self._luts[spec] = resolve(spec).lut
            except Exception:
                self._luts[spec] = None
        return self._luts[spec]

    def overlay_image(self):
        """Only the ink. The live picture behind it is frosted in final.frag."""
        image = QImage(*self.OVERLAY_SIZE, QImage.Format.Format_RGBA8888_Premultiplied)
        image.fill(Qt.GlobalColor.transparent)
        w = image.width() / 2 - 2 * self.PAD
        x = lambda t: self.fraction(t) * w
        with QPainter(image) as p:
            p.scale(2, 2)
            p.translate(self.PAD, 0)
            p.setRenderHint(QPainter.RenderHint.Antialiasing)
            font = ui_font(13, True)
            p.setFont(font)
            fm = QFontMetricsF(font)
            for start, end, role in self.song.sections:
                r = QRectF(x(start) + 1, 4, max(1., x(end) - x(start) - 2), 18)
                tint = QColor(ROLE_COLORS.get(role, "#8f9bb3"))
                tint.setAlpha(54)
                p.setPen(Qt.PenStyle.NoPen)
                p.setBrush(tint)
                p.drawRoundedRect(r, 4, 4)
                name = ROLE_NAMES.get(role, role.title())
                for label in (name, SHORT_ROLE.get(role, name), name[:1]):
                    if fm.horizontalAdvance(label) + 8 <= r.width():
                        p.setPen(QColor(255, 255, 255, 245))
                        p.drawText(r, Qt.AlignmentFlag.AlignCenter, label)
                        break

            p.setPen(Qt.PenStyle.NoPen)
            p.save()
            band = QPainterPath()
            band.addRoundedRect(QRectF(0, 24, w, 8), 4, 4)
            p.setClipPath(band)
            for start, end, group, sharp in self.song.movements:
                lut = self._lut(group)
                a, b = x(start), x(end)
                p.setBrush(_lut_gradient(lut, a, b) if lut is not None else QColor(255, 255, 255, 70))
                p.drawRect(QRectF(a, 24, max(1., b - a + .5), 8))
                if sharp > .4:
                    p.fillRect(QRectF(a, 24, 1.5, 8), QColor(255, 255, 255, 215))
            p.restore()
            for t in self.song.downbeats[::4]:
                p.fillRect(QRectF(x(t) - .5, 24, 1, 8), QColor(255, 255, 255, 85))
            for t in self.song.accents:
                p.fillRect(QRectF(x(t) - .75, 32, 1.5, 3), QColor(255, 255, 255, 185))
            for t in self.song.drops:
                xx = x(t)
                marker = QPainterPath()
                marker.moveTo(xx - 5, 16)
                marker.lineTo(xx + 5, 16)
                marker.lineTo(xx, 24)
                marker.closeSubpath()
                p.fillPath(marker, QColor(ROLE_COLORS["drop"]))
                p.fillRect(QRectF(xx - .75, 24, 1.5, 8), QColor(ROLE_COLORS["drop"]))
            self._axis(p, w, 35, QColor(240, 246, 255, 200))
        return image

    def paint(self, p: QPainter, w):
        s = self.song
        x = lambda t: self.fraction(t) * w
        dark = is_dark()
        left, vcenter = Qt.AlignmentFlag.AlignLeft, Qt.AlignmentFlag.AlignVCenter
        p.setPen(Qt.PenStyle.NoPen)

        # lane backgrounds: faint glass lanes
        p.setBrush(_ink(6 if dark else 10))
        p.drawRoundedRect(QRectF(0, Y_SEC, w, H_SEC), H_SEC / 2, H_SEC / 2)
        p.drawRoundedRect(QRectF(0, Y_MOV, w, H_MOV), 9, 9)

        # bar grid: every bar when there is room, else every 4th / 8th / 16th
        db = np.asarray(s.downbeats, np.float64)
        if len(db) > 1:
            step = 1
            px_bar = w / max(1, len(db))
            while px_bar * step < 6 and step < 64:
                step *= 2
            for i, t in enumerate(db[::step]):
                strong = step == 1 and (i % 4 == 0)
                p.setBrush(_ink((16 if strong else 8) if dark else (20 if strong else 10)))
                xx = x(t)
                p.drawRect(QRectF(xx - 0.5, Y_SEC, 1, Y_ACC + H_ACC - Y_SEC))

        # song parts
        font = ui_font(11, True)
        fm = QFontMetricsF(font)
        p.setFont(font)
        for t0, t1, role in s.sections:
            r = QRectF(x(t0) + 1, Y_SEC, max(1.0, x(t1) - x(t0) - 2), H_SEC)
            c = QColor(ROLE_COLORS.get(role, "#8f9bb3"))
            fill = QColor(c)
            fill.setAlpha(46 if dark else 40)
            edge = QColor(c)
            edge.setAlpha(120 if dark else 110)
            rad = min(r.height(), r.width()) / 2
            p.setPen(QPen(edge, 1))
            p.setBrush(fill)
            p.drawRoundedRect(r.adjusted(0.5, 0.5, -0.5, -0.5), rad, rad)
            p.setPen(Qt.PenStyle.NoPen)
            if r.width() > 14:                                   # small role-coloured dot
                p.setBrush(c)
                p.drawEllipse(QPointF(r.x() + 9, r.center().y()), 2.5, 2.5)
            name = ROLE_NAMES.get(role, role.title())
            room = r.width() - 20
            if fm.horizontalAdvance(name) > room:
                name = SHORT_ROLE.get(role, name)
            if fm.horizontalAdvance(name) > room:
                name = name[0] if room >= fm.horizontalAdvance(name[0]) else ""
            if name:
                p.setPen(_ink(225) if dark else QColor(20, 20, 20, 215))
                p.drawText(r.adjusted(16, 0, -3, 0), vcenter | left, name)

        # movement colour bands (gradient of the movement's palette)
        band = QPainterPath()
        band.addRoundedRect(QRectF(0, Y_MOV, w, H_MOV), 9, 9)
        p.save()
        p.setClipPath(band)
        p.setPen(Qt.PenStyle.NoPen)
        for t0, t1, g, sharp in s.movements:
            lut = self._lut(g)
            x0, x1 = x(t0), x(t1)
            r = QRectF(x0, Y_MOV, max(1.0, x1 - x0) + 0.5, H_MOV)      # contiguous: no fake edges
            p.setBrush(_ink(40) if lut is None else _lut_gradient(lut, r.left(), r.right()))
            p.drawRect(r)
        # soft gloss on top, slight shade at the bottom: reads as light, not as a chart
        gl = QLinearGradient(0, Y_MOV, 0, Y_MOV + H_MOV)
        gl.setColorAt(0, QColor(255, 255, 255, 34))
        gl.setColorAt(0.4, QColor(255, 255, 255, 0))
        gl.setColorAt(1, QColor(0, 0, 0, 26))
        p.setBrush(gl)
        p.drawRect(QRectF(0, Y_MOV, w, H_MOV))
        p.restore()
        rim = QLinearGradient(0, Y_MOV, 0, Y_MOV + H_MOV)      # glass rim, brighter at the top
        rim.setColorAt(0, QColor(255, 255, 255, 90))
        rim.setColorAt(1, QColor(255, 255, 255, 20))
        p.setPen(QPen(rim, 1))
        p.setBrush(Qt.BrushStyle.NoBrush)
        p.drawRoundedRect(QRectF(0.5, Y_MOV + 0.5, w - 1, H_MOV - 1), 8.5, 8.5)
        p.setPen(Qt.PenStyle.NoPen)

        # sudden changes: bright edge at the start of the movement
        for k, (t0, t1, g, sharp) in enumerate(s.movements):
            if k == 0 or sharp <= 0.4:
                continue
            xx = x(t0)
            a = min(1.0, (sharp - 0.4) / 0.5)          # 0 just over the threshold .. 1 a hard cut
            if a > 0.35:                                # glow only for the really sudden ones
                p.setBrush(QColor(255, 255, 255, int(80 * a)))
                p.drawRoundedRect(QRectF(xx - 3.5, Y_MOV - 3, 7, H_MOV + 6), 3.5, 3.5)
            lw = 1.2 + 1.2 * a
            ext = 3 * a
            p.setBrush(QColor(255, 255, 255, int(110 + 145 * a)))
            p.drawRoundedRect(QRectF(xx - lw / 2, Y_MOV - ext, lw, H_MOV + 2 * ext), lw / 2, lw / 2)

        # accents: small ticks under the band
        p.setBrush(_ink(150 if dark else 120))
        for t in np.asarray(s.accents, np.float64):
            p.drawRoundedRect(QRectF(x(t) - 1, Y_ACC, 2, H_ACC), 1, 1)

        # drops: marker on top plus a line through parts and band
        drop_c = QColor(ROLE_COLORS["drop"])
        for t in np.asarray(s.drops, np.float64):
            xx = x(t)
            line = QColor(drop_c)
            line.setAlpha(150)
            p.setBrush(line)
            p.drawRect(QRectF(xx - 0.75, Y_MARK + 8, 1.5, Y_MOV + H_MOV - Y_MARK - 8))
            tri = QPainterPath()
            tri.moveTo(xx - 6, Y_MARK + 1)
            tri.lineTo(xx + 6, Y_MARK + 1)
            tri.lineTo(xx, Y_MARK + H_MARK - 1)
            tri.closeSubpath()
            p.setBrush(drop_c)
            p.drawPath(tri)

        self._axis(p, w, Y_AXIS, _ink(130))

    def _axis(self, p, w, y, ink):
        left, vcenter = Qt.AlignmentFlag.AlignLeft, Qt.AlignmentFlag.AlignVCenter
        x = lambda t: self.fraction(t) * w
        a, b = self.span()
        dur = b - a
        font = num_font(7.5)
        fm = QFontMetricsF(font)
        lw = fm.horizontalAdvance("00:00") + 26
        step = next((st for st in (5, 10, 15, 30, 60, 120, 300, 600) if st / dur * w >= lw), 1200)
        p.setFont(font)
        t = (int(a // step) + 1) * step if a > 0.5 else step
        p.setPen(ink)
        p.drawText(QRectF(0, y, 60, H_AXIS), left | vcenter, fmt_time(a))
        end_txt = fmt_time(b)
        ew = fm.horizontalAdvance(end_txt)
        while t < b:
            xx = x(t)
            txt = fmt_time(t)
            tw = fm.horizontalAdvance(txt)
            if xx - tw / 2 > fm.horizontalAdvance("0:00") + 10 and xx + tw / 2 < w - ew - 10:
                p.drawText(QRectF(xx - 30, y, 60, H_AXIS), Qt.AlignmentFlag.AlignCenter, txt)
            t += step
        p.drawText(QRectF(w - 60, y, 60, H_AXIS), Qt.AlignmentFlag.AlignRight | vcenter, end_txt)


class SongMap(Painted):
    """The learned light show of the current song as a 2D timeline.

    Horizontal axis is song time. From top to bottom: drop markers, the song parts (intro /
    verse / chorus ...), one colour band per movement painted with that movement's palette,
    accent ticks and a time axis. Everything except the playhead is painted once into a
    cached pixmap (per size / song / palettes / theme), so the 10 Hz playhead updates stay
    cheap."""
    KIND = "songmap"

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setImplicitHeight(MAP_HEIGHT)
        self.setAcceptHoverEvents(True)
        self.timeline = None
        self.pos = None                  # playhead, song seconds (None = unknown)
        self.placeholder = ("", "", None)   # (title, text, progress 0..1 or None)
        self._pm = None
        self._key = None
        self._font = ui_font(11)
        self._font_t = ui_font(13.5, True)

    # ------------------------------------------------------------------ state
    def set_song(self, timeline: SongTimeline):
        if timeline is not self.timeline:
            self.timeline = timeline
            self._key = None
            self.update()

    def set_placeholder(self, title: str, text: str, progress=None):
        if progress is not None:
            progress = round(max(0.0, min(1.0, float(progress))), 3)
        ph = (title, text, progress)
        if self.timeline is not None or ph != self.placeholder:
            self.timeline, self.pos = None, None
            self.placeholder = ph
            self._key = None
            self.update()

    def set_pos(self, t):
        """Move the playhead (repaints just the strip around the old and new position)."""
        if self.timeline is None:
            return
        if t is not None:
            s = self.timeline.song
            t = float(min(max(t, s.pos0), s.end))
        old = self.pos
        if t == old:
            return
        self.pos = t
        if old is None or t is None or self._key is None:
            self.update()
            return
        xa, xb = self._x(old), self._x(t)
        if abs(xb - xa) < 0.05:
            return
        self.update(QRect(int(min(xa, xb)) - 8, 0, int(abs(xb - xa)) + 17, Y_ACC + H_ACC + 2))

    # ------------------------------------------------------------------ geometry
    def _x(self, t: float) -> float:
        return self.timeline.fraction(t) * self.width()

    def _t(self, x: float) -> float:
        a, b = self.timeline.span()
        return a + x / max(1.0, self.width()) * (b - a)

    # ------------------------------------------------------------------ painting
    def paint(self, p: QPainter):
        w, h = self.width(), self.height()
        dpr = self.dpr()
        acc = accent()
        key = (w, h, dpr, is_dark(), acc.rgb(), self.timeline, self.placeholder)
        if key != self._key or self._pm is None:
            self._pm = QPixmap(max(1, int(w * dpr)), max(1, int(h * dpr)))
            self._pm.setDevicePixelRatio(dpr)
            self._pm.fill(Qt.GlobalColor.transparent)
            bp = QPainter(self._pm)
            bp.setRenderHint(QPainter.RenderHint.Antialiasing)
            bp.setRenderHint(QPainter.RenderHint.TextAntialiasing)
            if self.timeline is None:
                self._paint_placeholder(bp, w, h)
            else:
                self.timeline.paint(bp, w)
            bp.end()
            self._key = key
        p.drawPixmap(0, 0, self._pm)
        if self.timeline is not None and self.pos is not None:
            p.setRenderHint(QPainter.RenderHint.Antialiasing)
            self._paint_playhead(p, acc)

    def _paint_placeholder(self, p: QPainter, w, h):
        title, text, prog = self.placeholder
        r = QRectF(0.5, 0.5, w - 1, h - 1)
        p.setBrush(_ink(8))
        pen = QPen(_ink(40), 1, Qt.PenStyle.DashLine)
        pen.setDashPattern([4, 3])
        p.setPen(pen)
        p.drawRoundedRect(r, 8, 8)
        ty = h / 2 - (24 if prog is not None else 18)
        p.setFont(self._font_t)
        p.setPen(_ink(215))
        p.drawText(QRectF(16, ty, w - 32, 20), Qt.AlignmentFlag.AlignCenter, title)
        p.setFont(self._font)
        p.setPen(_ink(140))
        p.drawText(QRectF(16, ty + 21, w - 32, 16), Qt.AlignmentFlag.AlignCenter, text)
        if prog is not None:
            bw = min(360.0, w * 0.5)
            x0, y0 = (w - bw) / 2, ty + 44
            p.setPen(Qt.PenStyle.NoPen)
            p.setBrush(_ink(30))
            p.drawRoundedRect(QRectF(x0, y0 + 1, bw, 2), 1, 1)
            p.setBrush(accent())
            p.drawRoundedRect(QRectF(x0, y0, max(4.0, bw * prog), 4), 2, 2)

    def _paint_playhead(self, p: QPainter, acc: QColor):
        xx = self._x(self.pos)
        top, bot = Y_SEC - 2, Y_ACC + H_ACC
        p.setPen(Qt.PenStyle.NoPen)
        halo = QColor(0, 0, 0, 110) if is_dark() else QColor(255, 255, 255, 190)
        p.setBrush(halo)
        p.drawRoundedRect(QRectF(xx - 2.5, top, 5, bot - top), 2.5, 2.5)
        p.setBrush(acc)
        p.drawRoundedRect(QRectF(xx - 1.25, top, 2.5, bot - top), 1.25, 1.25)
        p.setPen(QPen(halo, 2))
        p.drawEllipse(QPointF(xx, Y_SEC - 6), 5, 5)

    # ------------------------------------------------------------------ hover info
    def hoverMoveEvent(self, e):
        if self.timeline is None:
            return
        s = self.timeline.song
        t = self._t(e.position().x())
        part = next((r for a, b, r in s.sections if a <= t < b), "")
        mv = next(((g, sh) for a, b, g, sh in s.movements if a <= t < b), None)
        lines = [fmt_time(t) + (f"  ·  {ROLE_NAMES.get(part, part)}" if part else "")]
        if mv is not None:
            spec = self.timeline.specs.get(str(mv[0])) or self.timeline.fallback
            if spec.startswith("blend:"):
                _, pa, pb, f = spec.split(":")
                col = f"{label(pa)} → {label(pb)} ({float(f):.0%})"
            else:
                col = label(spec)
            lines.append(f"Movement {mv[0]}  ·  {col}")
        a, b = self.timeline.span()
        px = (b - a) / max(1.0, self.width())     # seconds per pixel
        if len(s.drops) and np.min(np.abs(np.asarray(s.drops, np.float64) - t)) < 6 * px:
            lines.append("Drop")
        QToolTip.showText(e.globalPosition().toPoint(), "\n".join(lines))

    def hoverLeaveEvent(self, e):
        QToolTip.hideText()


# =============================================================================== strip layout
EDGES = ("bottom", "top", "left", "right")
BAR = 14            # thickness of a bar (px)
GAP = 5             # between the screen and a bar, and between two bars on one edge
GRIP = 10           # the last px of a bar are its ends
MIN_LEN = 0.06      # shortest stretch of an edge a strip can cover
SNAP = 0.02


class StripLayout(Painted):
    """Where the strips hang around the screen: drag them into place.

    A picture of the screen with every strip as a bar next to the edge it follows, a bit
    like arranging displays in Windows: drag a bar to another edge or along its edge, drag
    an end to make it cover more or less, double-click to mirror it (the dot marks LED 1).
    The bars show the colours the strips are getting right now."""
    KIND = "layout"

    def __init__(self, parent=None):
        super().__init__(parent)
        self.items: list[dict] = []        # host, name, n, edge, a, b, mirror
        self.colours: dict = {}            # host -> (n, 3) uint8, in screen order (start -> end)
        self.aspect = 16 / 9
        self._drag = None                  # (host, "move" | "a" | "b", grab offset along the edge)
        self._hover = None
        self._bufs = []
        self.setAcceptedMouseButtons(Qt.MouseButton.LeftButton)
        self.setAcceptHoverEvents(True)
        self.setImplicitHeight(300)

    # ------------------------------------------------------------------ data
    def set_items(self, items: list[dict], colours: dict | None = None, aspect: float | None = None):
        """The strips as the engine has them. While a bar is being dragged, the editor's own
        copy of that strip wins (the engine follows it)."""
        if self._drag is not None:
            mine = self.item(self._drag[0])
            items = [mine if (mine is not None and it["host"] == mine["host"]) else it for it in items]
        self.items = items
        if colours is not None:
            self.colours = colours
        if aspect and 0.3 < aspect < 6:
            self.aspect = aspect
        self.update()

    def item(self, host: str):
        return next((it for it in self.items if it["host"] == host), None)

    # ------------------------------------------------------------------ geometry
    def screen_rect(self) -> QRectF:
        lanes = max(1, max((sum(1 for it in self.items if it["edge"] == e) for e in EDGES), default=1))
        m = GAP + lanes * (BAR + GAP) + 6
        w, h = self.width() - 2 * m, self.height() - 2 * m
        sw = min(w, h * self.aspect)
        sh = sw / self.aspect
        return QRectF((self.width() - sw) / 2, (self.height() - sh) / 2, sw, sh)

    def bar_rect(self, it: dict) -> QRectF:
        s = self.screen_rect()
        lane = [x["host"] for x in self.items if x["edge"] == it["edge"]].index(it["host"])
        off = GAP + lane * (BAR + GAP)
        a, b = it["a"], it["b"]
        if it["edge"] == "bottom":
            return QRectF(s.left() + a * s.width(), s.bottom() + off, (b - a) * s.width(), BAR)
        if it["edge"] == "top":
            return QRectF(s.left() + a * s.width(), s.top() - off - BAR, (b - a) * s.width(), BAR)
        if it["edge"] == "left":
            return QRectF(s.left() - off - BAR, s.top() + a * s.height(), BAR, (b - a) * s.height())
        return QRectF(s.right() + off, s.top() + a * s.height(), BAR, (b - a) * s.height())

    def along(self, edge: str, pos: QPointF) -> float:
        """Where pos is along an edge: 0 = left / top of the screen, 1 = right / bottom."""
        s = self.screen_rect()
        if edge in ("bottom", "top"):
            return (pos.x() - s.left()) / max(1.0, s.width())
        return (pos.y() - s.top()) / max(1.0, s.height())

    def nearest_edge(self, pos: QPointF) -> str:
        s = self.screen_rect()
        x, y = min(max(pos.x(), s.left()), s.right()), min(max(pos.y(), s.top()), s.bottom())
        dx, dy = pos.x() - x, pos.y() - y                      # outside the screen: how far
        d = {"bottom": abs(pos.y() - s.bottom()) + abs(dx), "top": abs(pos.y() - s.top()) + abs(dx),
             "left": abs(pos.x() - s.left()) + abs(dy), "right": abs(pos.x() - s.right()) + abs(dy)}
        return min(d, key=d.get)

    def hit(self, pos: QPointF):
        """(item, part) under the mouse: part is 'a' / 'b' for the ends, else 'move'."""
        for it in reversed(self.items):
            r = self.bar_rect(it).adjusted(-4, -4, 4, 4)
            if not r.contains(pos):
                continue
            horiz = it["edge"] in ("bottom", "top")
            p, lo, hi = (pos.x(), r.left(), r.right()) if horiz else (pos.y(), r.top(), r.bottom())
            grip = min(GRIP + 4, (hi - lo) / 3)
            return it, ("a" if p - lo < grip else "b" if hi - p < grip else "move")
        return None, ""

    # ------------------------------------------------------------------ mouse
    @staticmethod
    def _snap(v: float) -> float:
        for target in (0.0, 0.5, 1.0):
            if abs(v - target) < SNAP:
                return target
        return v

    def _emit(self, it: dict):
        if backend is not None:
            backend.strip_moved(it["host"], it["edge"], float(it["a"]), float(it["b"]), bool(it["mirror"]))
        self.update()

    def mousePressEvent(self, e):
        it, part = self.hit(e.position())
        if it is None or e.button() != Qt.MouseButton.LeftButton:
            e.ignore()
            return
        centre = (it["a"] + it["b"]) / 2
        self._drag = (it["host"], part, self.along(it["edge"], e.position()) - centre)
        self.setKeepMouseGrab(True)            # the page must not scroll while a bar is dragged
        e.accept()

    def hoverMoveEvent(self, e):
        it, part = self.hit(e.position())
        self._hover = it["host"] if it else None
        if it is None:
            self.unsetCursor()
        elif part == "move":
            self.setCursor(Qt.CursorShape.SizeAllCursor)
        else:
            self.setCursor(Qt.CursorShape.SizeHorCursor if it["edge"] in ("bottom", "top")
                           else Qt.CursorShape.SizeVerCursor)
        self.update()

    def mouseMoveEvent(self, e):
        pos = e.position()
        if self._drag is None:
            return
        host, part, grab = self._drag
        it = self.item(host)
        if it is None:
            return
        if part == "move":
            edge = self.nearest_edge(pos)
            if edge != it["edge"]:                      # onto another edge: hold it by its middle
                it["edge"], grab = edge, 0.0
                self._drag = (host, part, grab)
            length = min(1.0, it["b"] - it["a"])
            a = self.along(edge, pos) - grab - length / 2
            a = min(max(a, 0.0), 1.0 - length)
            if abs(a) < SNAP:
                a = 0.0
            elif abs(a + length - 1.0) < SNAP:
                a = 1.0 - length
            elif abs(a + length / 2 - 0.5) < SNAP:
                a = 0.5 - length / 2
            it["a"], it["b"] = a, a + length
        else:
            v = self._snap(min(max(self.along(it["edge"], pos), 0.0), 1.0))
            if part == "a":
                it["a"] = min(v, it["b"] - MIN_LEN)
            else:
                it["b"] = max(v, it["a"] + MIN_LEN)
        self._emit(it)

    def mouseReleaseEvent(self, e):
        self._drag = None
        self.setKeepMouseGrab(False)

    def mouseDoubleClickEvent(self, e):
        it, _ = self.hit(e.position())
        if it is not None:
            it["mirror"] = not it["mirror"]
            self._drag = None
            self._emit(it)

    def hoverLeaveEvent(self, e):
        self._hover = None
        self.update()

    # ------------------------------------------------------------------ paint
    def paint(self, p: QPainter):
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        dark = is_dark()
        ink = QColor(255, 255, 255) if dark else QColor(0, 0, 0)
        s = self.screen_rect()
        # the screen
        face = QColor(ink)
        face.setAlpha(14 if dark else 10)
        rim = QColor(ink)
        rim.setAlpha(70)
        p.setPen(QPen(rim, 1.5))
        p.setBrush(face)
        p.drawRoundedRect(s, 8, 8)
        faint = QColor(ink)
        faint.setAlpha(120)
        p.setPen(faint)
        p.setFont(ui_font(13))
        tip = ("Drag a strip to its edge\nDrag its ends to set what it covers\n"
               "Double-click to mirror (the dot is LED 1)") if self.items else "No strips connected yet"
        p.drawText(s.adjusted(20, 34, -20, -34), int(Qt.AlignmentFlag.AlignCenter), tip)
        self._bufs = []
        p.setFont(ui_font(11))
        for it in self.items:
            r = self.bar_rect(it)
            horiz = it["edge"] in ("bottom", "top")
            active = (self._drag is not None and self._drag[0] == it["host"]) or self._hover == it["host"]
            path = QPainterPath()
            path.addRoundedRect(r, BAR / 2, BAR / 2)
            col = self.colours.get(it["host"])
            if col is not None and len(col):
                # the strip's own light, a little lifted so dark colours still read
                c = (np.power(np.asarray(col, np.float32) / 255.0, 0.7) * 215 + 40).astype(np.uint8)
                img = np.ascontiguousarray(c[None, :, :] if horiz else c[:, None, :])
                self._bufs.append(img)
                q = QImage(img.data, img.shape[1], img.shape[0], img.shape[1] * 3, QImage.Format.Format_RGB888)
                p.save()
                p.setClipPath(path)
                p.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform)
                p.drawImage(r, q)
                p.restore()
                p.setBrush(Qt.BrushStyle.NoBrush)
            else:
                p.setBrush(accent())
            edge = QColor(ink)
            edge.setAlpha(230 if active else 90)
            p.setPen(QPen(edge, 2.0 if active else 1.0))
            p.drawPath(path)
            # LED 1: a dot at the end the strip starts from
            at_start = not it["mirror"]
            if horiz:
                dot = QPointF(r.left() + BAR / 2 if at_start else r.right() - BAR / 2, r.center().y())
            else:
                dot = QPointF(r.center().x(), r.top() + BAR / 2 if at_start else r.bottom() - BAR / 2)
            p.setPen(QPen(QColor(0, 0, 0, 160), 1))
            p.setBrush(QColor(255, 255, 255))
            p.drawEllipse(dot, 3.6, 3.6)
            # its name, just inside the screen next to the bar
            text = f"{it['name']} · {it['n']} LEDs" if it.get("n") else it["name"]
            p.setPen(ink if active else faint)
            box = QRectF(0, 0, 220, 16)
            lane = [x["host"] for x in self.items if x["edge"] == it["edge"]].index(it["host"]) * 15   # a line each
            if it["edge"] == "bottom":
                box.moveCenter(QPointF(min(max(r.center().x(), s.left() + 112), s.right() - 112),
                                       s.bottom() - 13 - lane))
                flags = Qt.AlignmentFlag.AlignCenter
            elif it["edge"] == "top":
                box.moveCenter(QPointF(min(max(r.center().x(), s.left() + 112), s.right() - 112), s.top() + 13 + lane))
                flags = Qt.AlignmentFlag.AlignCenter
            elif it["edge"] == "left":
                y = min(max(r.center().y() - 8 + lane, s.top() + 30), s.bottom() - 46)
                box.moveTopLeft(QPointF(s.left() + 10, y))
                flags = Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter
            else:
                y = min(max(r.center().y() - 8 + lane, s.top() + 30), s.bottom() - 46)
                box.moveTopRight(QPointF(s.right() - 10, y))
                flags = Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter
            p.drawText(box, int(flags), text)


# =============================================================================== controller
VW, VH = 1000.0, 452.0          # the picture is drawn in these units and scaled to the item
PAD_TINT = {"blinder": "#ffc56e", "strobe": "#ffffff", "blackout": "#7d8594", "jets": "#aee4ff",
            "fireworks": "#ff5fb0", "mirror": "#cfd9ff", "shockwave": "#7affd4", "riser": "#ffe27a",
            "sweep": "#ff8a4c", "flash": "#c77dff", "glitter": "#f4f4ff", "lightning": "#8fb8ff",
            "colours": "#b388ff", "record": "#ff4d4d", "none": "#555b66"}
LOOK_TINT = "#4cc2ff"
BLACK = (1, 3, 6, 8, 10)


def pad_id(i: int) -> str:
    return f"{'AB'[i // 8]}{i % 8 + 1}"


class ControllerView(Painted):
    """The MIDI controller as a picture: pads with their job, knobs with their value, the
    keys in their note colours. It lights up as you play; a click picks a control."""
    KIND = "controller"

    def __init__(self, parent=None):
        super().__init__(parent)
        self._hits: list = []           # (QRectF in picture units, kind, index)
        self._xf = QTransform()
        self.setAcceptedMouseButtons(Qt.MouseButton.LeftButton)
        self.setCursor(Qt.CursorShape.PointingHandCursor)

    def mousePressEvent(self, e):
        inv, ok = self._xf.inverted()
        if not ok or backend is None:
            return
        pt = inv.map(e.position())
        for r, kind, i in self._hits:
            if r.contains(pt):
                backend.ctl.pick(kind, i)
                self.update()
                return

    def paint(self, p: QPainter):
        if backend is None:
            return
        from .midi import N_KEYS, N_KNOBS, job_name
        ctl = backend.ctl
        m, d = ctl.midi, ctl.engine.director
        sel, bank = ctl.sel, ctl.bank
        dark = is_dark()
        ink = QColor(255, 255, 255) if dark else QColor(20, 20, 24)
        dim = QColor(ink)
        dim.setAlpha(150)
        faint = QColor(ink)
        faint.setAlpha(34)
        acc = accent()
        A = Qt.AlignmentFlag
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        s = min(self.width() / VW, self.height() / VH)
        self._xf = QTransform().translate((self.width() - VW * s) / 2, (self.height() - VH * s) / 2).scale(s, s)
        p.setTransform(self._xf, True)                # on top of the display scale
        hits = []

        body = QPainterPath()
        body.addRoundedRect(QRectF(1, 1, VW - 2, VH - 2), 22, 22)
        p.fillPath(body, QColor(255, 255, 255, 9) if dark else QColor(255, 255, 255, 170))
        p.setPen(QPen(faint, 1))
        p.drawPath(body)

        def selected(kind, i=0):
            return sel == (kind, i) or (kind == "keys" and sel[0] == "keys")

        def outline(r: QRectF, kind, i=0, radius=10.0):
            hits.append((QRectF(r), kind, i))
            if selected(kind, i):
                p.setPen(QPen(acc, 2.4))
                p.setBrush(Qt.BrushStyle.NoBrush)
                p.drawRoundedRect(r.adjusted(-4, -4, 4, 4), radius + 3, radius + 3)

        # ---- wheels
        for k, (kind, val, name, cap) in enumerate((("pitch", 0.5 - 0.5 * m.pitch, "PITCH", "moves\nthe spot"),
                                                   ("mod", 1.0 - m.mod, "MOD", "opens\nthe spot"))):
            x = 26 + k * 60
            slot = QRectF(x, 34, 34, 150)
            p.setPen(QPen(faint, 1))
            p.setBrush(QColor(0, 0, 0, 70) if dark else QColor(0, 0, 0, 22))
            p.drawRoundedRect(slot, 9, 9)
            lit = (m.mod if kind == "mod" else abs(m.pitch))
            c = QColor(acc)
            c.setAlpha(int(110 + 145 * min(1.0, lit)))
            p.setPen(Qt.PenStyle.NoPen)
            p.setBrush(c)
            p.drawRoundedRect(QRectF(x + 4, 38 + val * 126, 26, 16), 5, 5)
            p.setPen(ink)
            p.setFont(ui_font(11, True))
            p.drawText(QRectF(x - 12, 190, 58, 16), A.AlignCenter, name)
            p.setPen(dim)
            p.setFont(ui_font(10.5))
            p.drawText(QRectF(x - 12, 206, 58, 30), A.AlignHCenter | A.AlignTop, cap)
            outline(QRectF(x - 8, 30, 50, 206), kind)

        # ---- pads (the bottom row is 1-4, the top row 5-8, as on the controller)
        for k in range(8):
            i = bank * 8 + k
            col, row = k % 4, 0 if k >= 4 else 1
            r = QRectF(146 + col * 97, 30 + row * 105, 89, 97)
            job = m.map["pads"][i]["job"]
            tint = QColor(PAD_TINT.get(job, LOOK_TINT if job.startswith("look:") else acc.name()))
            lv = float(m.pad_lv[i])
            if (job == "hold" and d.hold) or (job == "record" and m.recording) or \
                    (job.startswith("look:") and ((d.picked and d.cur_name == job[5:]) or m.solo == job[5:])):
                lv = max(lv, 0.75)
            fill = QColor(tint)
            fill.setAlpha(int(26 + 215 * min(1.0, lv)))
            edge = QColor(tint)
            edge.setAlpha(170)
            p.setPen(QPen(edge, 1.3))
            p.setBrush(fill)
            p.drawRoundedRect(r, 11, 11)
            on_light = lv > 0.5 and tint.lightness() > 150
            p.setPen(QColor(20, 20, 24) if on_light else dim)
            p.setFont(num_font(8.5))
            p.drawText(r.adjusted(8, 6, -6, 0), A.AlignLeft | A.AlignTop, pad_id(i))
            if job.startswith("look:"):
                p.drawText(r.adjusted(8, 6, -8, 0), A.AlignRight | A.AlignTop, "LOOK")
            p.setPen(QColor(20, 20, 24) if on_light else ink)
            name, size = job_name(job), 13.5
            p.setFont(ui_font(size, True))
            widest = max(p.fontMetrics().horizontalAdvance(w) for w in name.split())
            if widest > 75:                                   # a long word (Kaleidoscope) is set smaller
                p.setFont(ui_font(size * 75 / widest, True))
            p.drawText(r.adjusted(7, 22, -7, -6), A.AlignCenter | Qt.TextFlag.TextWordWrap, name)
            outline(r, "pads", i, 11)

        # ---- transport and bank
        for k, (kind, text, on) in enumerate((("rec", "●  REC", m.recording), ("stop", "■  STOP", False),
                                             ("play", "▶  PLAY", m.play))):
            r = QRectF(546, 30 + k * 48, 76, 40)
            c = QColor("#ff4d4d") if kind == "rec" else QColor(ink)
            fill = QColor(c)
            fill.setAlpha(210 if (on and kind == "rec") else (40 if on else 14))
            p.setPen(QPen(faint, 1))
            p.setBrush(fill)
            p.drawRoundedRect(r, 8, 8)
            p.setPen(QColor(255, 255, 255) if (on and kind == "rec") else (c if kind == "rec" else ink))
            p.setFont(ui_font(11, True))
            p.drawText(r, A.AlignCenter, text)
            outline(r, kind, 0, 8)
        p.setPen(dim)
        p.setFont(ui_font(10.5))
        p.drawText(QRectF(540, 178, 88, 54), A.AlignHCenter | A.AlignTop | Qt.TextFlag.TextWordWrap,
                   f"showing\npad bank {'AB'[bank]}")

        # ---- knobs (1-4 on top, 5-8 below)
        for i in range(N_KNOBS):
            col, row = i % 4, i // 4
            cx, cy = 680 + col * 88, 62 + row * 105
            job = m.map["knobs"][i]["job"]
            v = m.knob_value(i)
            touch = float(m.knob_touch[i])
            p.setBrush(QColor(0, 0, 0, 70) if dark else QColor(0, 0, 0, 20))
            p.setPen(QPen(faint, 1))
            p.drawEllipse(QPointF(cx, cy), 27, 27)
            arc = QRectF(cx - 31, cy - 31, 62, 62)
            p.setBrush(Qt.BrushStyle.NoBrush)
            p.setPen(QPen(faint, 4, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap))
            p.drawArc(arc, 225 * 16, -270 * 16)
            if job != "none":
                c = QColor(acc)
                c.setAlpha(int(170 + 85 * touch))
                p.setPen(QPen(c, 4, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap))
                if job in ("hue", "timing"):                       # these turn both ways from the middle
                    p.drawArc(arc, 90 * 16, int(-270 * 16 * (v - 0.5)))
                else:
                    p.drawArc(arc, 225 * 16, int(-270 * 16 * v))
            p.setPen(ink)
            p.setFont(num_font(8.5))
            p.drawText(QRectF(cx - 27, cy - 10, 54, 20), A.AlignCenter, m.knob_text(i))
            p.setFont(ui_font(12, True))
            p.drawText(QRectF(cx - 44, cy + 34, 88, 18), A.AlignCenter, job_name(job))
            p.setPen(dim)
            p.setFont(num_font(8))
            p.drawText(QRectF(cx - 44, cy - 46, 22, 14), A.AlignLeft | A.AlignVCenter, str(i + 1))
            outline(QRectF(cx - 42, cy - 44, 84, 98), "knobs", i, 12)

        # ---- keys
        x0, y0, kw, kh = 30.0, 262.0, (VW - 60) / 22.0, 138.0
        lit = {n - m.key_lo: (k[2], n) for n, k in list(m.keys.items())}
        whites, blacks, wi = [], [], 0
        for i in range(N_KEYS):
            if i % 12 in BLACK:
                blacks.append((i, QRectF(x0 + wi * kw - kw * 0.3, y0, kw * 0.6, kh * 0.6)))
            else:
                whites.append((i, QRectF(x0 + wi * kw + 1, y0, kw - 2, kh)))
                wi += 1
        for group, base in ((whites, QColor(236, 238, 242) if dark else QColor(255, 255, 255)),
                            (blacks, QColor(22, 23, 27))):
            for i, r in group:
                c = QColor(base)
                if i in lit:
                    lv, note = lit[i]
                    rgb = CHROMA_COLORS[note % 12] * (0.45 + 0.55 * min(1.0, lv))
                    c = QColor(int(rgb[0] * 255), int(rgb[1] * 255), int(rgb[2] * 255))
                p.setPen(QPen(QColor(0, 0, 0, 90), 1))
                p.setBrush(c)
                p.drawRoundedRect(r, 3.5, 3.5)
        outline(QRectF(x0, y0, VW - 60, kh), "keys", 0, 6)
        p.setPen(dim)
        p.setFont(ui_font(11.5))
        p.drawText(QRectF(x0, y0 + kh + 8, 300, 18), A.AlignLeft | A.AlignVCenter, "◀  left end of the strip")
        p.drawText(QRectF(VW - 330, y0 + kh + 8, 300, 18), A.AlignRight | A.AlignVCenter,
                   "right end of the strip  ▶")
        p.setPen(ink)
        p.drawText(QRectF(x0, y0 + kh + 8, VW - 60, 18), A.AlignCenter,
                   "KEYS: a light piano  ·  each key a place on the strip  ·  the note is the colour")
        self._hits = hits


def register():
    """Make the items known to QML as `import Rave`."""
    for cls in (LedStrip, Spectrum, PaletteBar, BandPreview, Badge, SongMap, StripLayout, ControllerView):
        qmlRegisterType(cls, "Rave", 1, 0, cls.__name__)
