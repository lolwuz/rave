"""Song map: the learned light show of the current song as a 2D timeline.

Horizontal axis is song time. From top to bottom: drop markers, the song parts
(intro / verse / chorus ...), one colour band per movement painted with that
movement's palette, accent ticks and a time axis. Everything except the playhead
is painted once into a cached pixmap (per size / song / palettes / theme), so
resizing and the 10 Hz playhead updates stay cheap."""
from __future__ import annotations

import numpy as np
from PySide6.QtCore import QPointF, QRect, QRectF, Qt
from PySide6.QtGui import QColor, QFont, QFontMetricsF, QLinearGradient, QPainter, QPainterPath, QPen, QPixmap
from PySide6.QtWidgets import QSizePolicy, QToolTip, QWidget
from qfluentwidgets import isDarkTheme, themeColor

from .fonts import num_font
from .palettes import resolve
from .theme import ROLE_NAMES

ROLE_COLORS = {"intro": "#8f9bb3", "verse": "#5b9dff", "chorus": "#b47cff", "breakdown": "#2fbfc9",
               "build": "#ffaa3b", "drop": "#ff4f7b"}
SHORT_ROLE = {"breakdown": "Break", "build": "Build"}

# vertical layout (px)
Y_MARK, H_MARK = 0, 13          # drop markers
Y_SEC, H_SEC = 15, 22           # song parts
Y_MOV, H_MOV = 41, 30           # movement colour bands
Y_ACC, H_ACC = 74, 6            # accent ticks
Y_AXIS, H_AXIS = 83, 15         # time labels
HEIGHT = Y_AXIS + H_AXIS


def fmt_time(t: float) -> str:
    m, s = divmod(int(max(0.0, t)), 60)
    return f"{m}:{s:02d}"


class SongMap(QWidget):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setFixedHeight(HEIGHT)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
        self.setMouseTracking(True)
        self.song = None
        self.specs: dict = {}            # movement group -> palette spec
        self.fallback = ""
        self.pos = None                  # playhead, song seconds (None = unknown)
        self.placeholder = ("", "", None)   # (title, text, progress 0..1 or None)
        self._pm = None
        self._key = None
        self._luts: dict = {}
        self._font = QFont("Segoe UI Variable Small", 8)
        self._font_num = num_font(7.5)          # time axis: fixed-width digits
        self._font_b = QFont("Segoe UI Variable Small", 8)
        self._font_b.setWeight(QFont.DemiBold)
        self._font_t = QFont("Segoe UI Variable Text", 10)
        self._font_t.setWeight(QFont.DemiBold)

    # ------------------------------------------------------------------ state
    def set_song(self, song, specs: dict, fallback: str):
        """Show a learned song. specs: {group: palette spec}; fallback for groups without one."""
        if song is not self.song or specs != self.specs or fallback != self.fallback:
            self.song, self.specs, self.fallback = song, dict(specs), fallback
            self._key = None
            self.update()

    def set_placeholder(self, title: str, text: str, progress=None):
        if progress is not None:
            progress = round(max(0.0, min(1.0, float(progress))), 3)
        ph = (title, text, progress)
        if self.song is not None or ph != self.placeholder:
            self.song, self.pos = None, None
            self.placeholder = ph
            self._key = None
            self.update()

    def set_pos(self, t):
        """Move the playhead (repaints just the strip around the old and new position)."""
        if self.song is None:
            return
        if t is not None:
            t = float(min(max(t, self.song.pos0), self.song.end))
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
    def _span(self):
        s = self.song
        return s.pos0, max(s.pos0 + 1.0, s.end)

    def _x(self, t: float) -> float:
        a, b = self._span()
        return (t - a) / (b - a) * self.width()

    def _t(self, x: float) -> float:
        a, b = self._span()
        return a + x / max(1, self.width()) * (b - a)

    def _lut(self, group) -> np.ndarray:
        spec = self.specs.get(str(group)) or self.fallback
        if spec not in self._luts:
            try:
                self._luts[spec] = resolve(spec).lut
            except Exception:
                self._luts[spec] = None
        return self._luts[spec]

    # ------------------------------------------------------------------ colours
    @staticmethod
    def _ink(alpha: int) -> QColor:
        return QColor(255, 255, 255, alpha) if isDarkTheme() else QColor(0, 0, 0, alpha)

    # ------------------------------------------------------------------ painting
    def paintEvent(self, e):
        w, h = self.width(), self.height()
        dpr = self.devicePixelRatioF()
        acc = QColor(themeColor())
        key = (w, h, dpr, isDarkTheme(), acc.rgb(), id(self.song), tuple(sorted(self.specs.items())),
               self.fallback, self.placeholder)
        if key != self._key or self._pm is None:
            self._pm = QPixmap(max(1, int(w * dpr)), max(1, int(h * dpr)))
            self._pm.setDevicePixelRatio(dpr)
            self._pm.fill(Qt.transparent)
            bp = QPainter(self._pm)
            bp.setRenderHint(QPainter.Antialiasing)
            bp.setRenderHint(QPainter.TextAntialiasing)
            if self.song is None:
                self._paint_placeholder(bp, w, h)
            else:
                self._paint_static(bp, w)
            bp.end()
            self._key = key
        p = QPainter(self)
        p.drawPixmap(0, 0, self._pm)
        if self.song is not None and self.pos is not None:
            p.setRenderHint(QPainter.Antialiasing)
            self._paint_playhead(p, acc)

    def _paint_placeholder(self, p: QPainter, w, h):
        title, text, prog = self.placeholder
        r = QRectF(0.5, 0.5, w - 1, h - 1)
        p.setBrush(self._ink(8))
        pen = QPen(self._ink(40), 1, Qt.DashLine)
        pen.setDashPattern([4, 3])
        p.setPen(pen)
        p.drawRoundedRect(r, 8, 8)
        ty = h / 2 - (24 if prog is not None else 18)
        p.setFont(self._font_t)
        p.setPen(self._ink(215))
        p.drawText(QRectF(16, ty, w - 32, 20), Qt.AlignCenter, title)
        p.setFont(self._font)
        p.setPen(self._ink(140))
        p.drawText(QRectF(16, ty + 21, w - 32, 16), Qt.AlignCenter, text)
        if prog is not None:
            bw = min(360.0, w * 0.5)
            x0, y0 = (w - bw) / 2, ty + 44
            p.setPen(Qt.NoPen)
            p.setBrush(self._ink(30))
            p.drawRoundedRect(QRectF(x0, y0 + 1, bw, 2), 1, 1)
            p.setBrush(themeColor())
            p.drawRoundedRect(QRectF(x0, y0, max(4.0, bw * prog), 4), 2, 2)

    def _paint_static(self, p: QPainter, w):
        s = self.song
        x = self._x
        dark = isDarkTheme()
        p.setPen(Qt.NoPen)

        # lane backgrounds: faint glass lanes
        p.setBrush(self._ink(6 if dark else 10))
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
                p.setBrush(self._ink((16 if strong else 8) if dark else (20 if strong else 10)))
                xx = x(t)
                p.drawRect(QRectF(xx - 0.5, Y_SEC, 1, Y_ACC + H_ACC - Y_SEC))

        # song parts
        fm = QFontMetricsF(self._font_b)
        p.setFont(self._font_b)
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
            p.setPen(Qt.NoPen)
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
                p.setPen(self._ink(225) if dark else QColor(20, 20, 20, 215))
                p.drawText(r.adjusted(16, 0, -3, 0), Qt.AlignVCenter | Qt.AlignLeft, name)

        # movement colour bands (gradient of the movement's palette)
        band = QPainterPath()
        band.addRoundedRect(QRectF(0, Y_MOV, w, H_MOV), 9, 9)
        p.save()
        p.setClipPath(band)
        p.setPen(Qt.NoPen)
        for t0, t1, g, sharp in s.movements:
            lut = self._lut(g)
            x0, x1 = x(t0), x(t1)
            r = QRectF(x0, Y_MOV, max(1.0, x1 - x0) + 0.5, H_MOV)      # contiguous: no fake edges
            if lut is None:
                p.setBrush(self._ink(40))
            else:
                grad = QLinearGradient(r.left(), 0, r.right(), 0)
                for i in list(range(0, 256, 16)) + [255]:
                    c = lut[i] * 255
                    grad.setColorAt(i / 255, QColor(int(c[0]), int(c[1]), int(c[2])))
                p.setBrush(grad)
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
        p.setBrush(Qt.NoBrush)
        p.drawRoundedRect(QRectF(0.5, Y_MOV + 0.5, w - 1, H_MOV - 1), 8.5, 8.5)
        p.setPen(Qt.NoPen)

        # sudden changes: bright edge at the start of the movement
        for k, (t0, t1, g, sharp) in enumerate(s.movements):
            if k == 0 or sharp <= 0.4:
                continue
            xx = x(t0)
            a = min(1.0, (sharp - 0.4) / 0.5)          # 0 just over the threshold .. 1 a hard cut
            p.setPen(Qt.NoPen)
            if a > 0.35:                                # glow only for the really sudden ones
                p.setBrush(QColor(255, 255, 255, int(80 * a)))
                p.drawRoundedRect(QRectF(xx - 3.5, Y_MOV - 3, 7, H_MOV + 6), 3.5, 3.5)
            lw = 1.2 + 1.2 * a
            ext = 3 * a
            p.setBrush(QColor(255, 255, 255, int(110 + 145 * a)))
            p.drawRoundedRect(QRectF(xx - lw / 2, Y_MOV - ext, lw, H_MOV + 2 * ext), lw / 2, lw / 2)

        # accents: small ticks under the band
        p.setPen(Qt.NoPen)
        p.setBrush(self._ink(150 if dark else 120))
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

        # time axis
        a, b = self._span()
        dur = b - a
        fm = QFontMetricsF(self._font_num)
        lw = fm.horizontalAdvance("00:00") + 26
        step = next((st for st in (5, 10, 15, 30, 60, 120, 300, 600) if st / dur * w >= lw), 1200)
        p.setFont(self._font_num)
        t = (int(a // step) + 1) * step if a > 0.5 else step
        p.setPen(self._ink(130))
        p.drawText(QRectF(0, Y_AXIS, 60, H_AXIS), Qt.AlignLeft | Qt.AlignVCenter, fmt_time(a))
        end_txt = fmt_time(b)
        ew = fm.horizontalAdvance(end_txt)
        while t < b:
            xx = x(t)
            txt = fmt_time(t)
            tw = fm.horizontalAdvance(txt)
            if xx - tw / 2 > fm.horizontalAdvance("0:00") + 10 and xx + tw / 2 < w - ew - 10:
                p.setPen(self._ink(130))
                p.drawText(QRectF(xx - 30, Y_AXIS, 60, H_AXIS), Qt.AlignCenter, txt)
            t += step
        p.setPen(self._ink(130))
        p.drawText(QRectF(w - 60, Y_AXIS, 60, H_AXIS), Qt.AlignRight | Qt.AlignVCenter, end_txt)

    def _paint_playhead(self, p: QPainter, acc: QColor):
        xx = self._x(self.pos)
        top, bot = Y_SEC - 2, Y_ACC + H_ACC
        p.setPen(Qt.NoPen)
        halo = QColor(0, 0, 0, 110) if isDarkTheme() else QColor(255, 255, 255, 190)
        p.setBrush(halo)
        p.drawRoundedRect(QRectF(xx - 2.5, top, 5, bot - top), 2.5, 2.5)
        p.setBrush(acc)
        p.drawRoundedRect(QRectF(xx - 1.25, top, 2.5, bot - top), 1.25, 1.25)
        p.setPen(QPen(halo, 2))
        p.drawEllipse(QPointF(xx, Y_SEC - 6), 5, 5)

    # ------------------------------------------------------------------ hover info
    def mouseMoveEvent(self, e):
        s = self.song
        if s is None:
            return
        t = self._t(e.position().x())
        part = next((r for a, b, r in s.sections if a <= t < b), "")
        mv = next(((g, sh) for a, b, g, sh in s.movements if a <= t < b), None)
        lines = [fmt_time(t) + (f"  ·  {ROLE_NAMES.get(part, part)}" if part else "")]
        if mv is not None:
            spec = self.specs.get(str(mv[0])) or self.fallback
            if spec.startswith("blend:"):
                _, pa, pb, f = spec.split(":")
                col = f"{pa.replace('_', ' ')} → {pb.replace('_', ' ')} ({float(f):.0%})"
            else:
                col = spec.replace("_", " ")
            lines.append(f"Movement {mv[0]}  ·  {col}")
        px = (self._span()[1] - self._span()[0]) / max(1, self.width())     # seconds per pixel
        if len(s.drops) and np.min(np.abs(np.asarray(s.drops, np.float64) - t)) < 6 * px:
            lines.append("Drop")
        QToolTip.showText(e.globalPosition().toPoint(), "\n".join(lines), self)

    def leaveEvent(self, e):
        QToolTip.hideText()
