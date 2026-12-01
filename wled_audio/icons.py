"""Monochrome line icons and small status widgets.

The app is Windows 11 Fluent: single-colour icons, Segoe UI, the accent colour.
Fluent's own icon set has no genre pictograms, so the few the header needs are
drawn here as 24x24 line icons (1.8 px stroke, round caps), in the same weight as
Fluent's icons. They are tinted at render time, so they follow light/dark mode.

No emoji anywhere in the UI: they render in full colour in a different style per
glyph and clash with the rest of the interface.
"""
from __future__ import annotations

from PySide6.QtCore import QByteArray, QRectF, QSize, Qt
from PySide6.QtGui import (QColor, QFont, QFontMetricsF, QIcon, QLinearGradient, QPainter, QPainterPath, QPen,
                           QPixmap)
from PySide6.QtSvg import QSvgRenderer
from PySide6.QtWidgets import QSizePolicy, QWidget
from qfluentwidgets import isDarkTheme, themeColor

# inner SVG markup per icon (viewBox 0 0 24 24, stroked with the tint colour)
_ICONS = {
    # genres
    "edm": '<path d="M6 4v9M6 17v3M12 4v2M12 10v10M18 4v7M18 15v5"/>'
           '<circle cx="6" cy="15" r="2"/><circle cx="12" cy="8" r="2"/><circle cx="18" cy="13" r="2"/>',
    "hiphop": '<rect x="9" y="3" width="6" height="11" rx="3"/><path d="M5.5 11a6.5 6.5 0 0 0 13 0M12 17.5V21M9 21h6"/>',
    "pop": '<path d="M11 3.5l1.9 5.1 5.1 1.9-5.1 1.9L11 17.5l-1.9-5.1L4 10.5l5.1-1.9z"/>'
           '<path d="M18.5 14.5l.8 1.9 1.9.8-1.9.8-.8 1.9-.8-1.9-1.9-.8 1.9-.8z"/>',
    "rock": '<path d="M12 21c-1.8 0-7-7.6-7-12.3C5 5.1 8.1 3 12 3s7 2.1 7 5.7C19 13.4 13.8 21 12 21z"/>'
            '<path d="M9.5 9.5l5 0"/>',
    "metal": '<path d="M13 2.5L4.5 13.5h6.5l-1 8 8.5-11h-6.5z"/>',
    "chill": '<path d="M3 9.5c1.5-1.6 3-1.6 4.5 0s3 1.6 4.5 0 3-1.6 4.5 0 3 1.6 4.5 0"/>'
             '<path d="M3 15c1.5-1.6 3-1.6 4.5 0s3 1.6 4.5 0 3-1.6 4.5 0 3 1.6 4.5 0"/>',
    "classical": '<path d="M9 18V6l11-2.5v12"/><circle cx="6.5" cy="18" r="2.5"/><circle cx="17.5" cy="15.5" r="2.5"/>',
    "jazz": '<rect x="3" y="4" width="18" height="16" rx="2.5"/>'
            '<path d="M7.5 4v9h3V4M13.5 4v9h3V4M9 13v7M15 13v7"/>',
    "acoustic": '<path d="M9 10.5h6c1.6 0 2.5 1.3 2 2.7-.3.8-.1 1.5.6 2.2 1.7 1.8.4 5.1-2.6 5.1H9c-3 0-4.3-3.3-2.6-5.1'
                '.7-.7.9-1.4.6-2.2-.5-1.4.4-2.7 2-2.7z"/>'
                '<circle cx="12" cy="15.5" r="1.6"/><path d="M12 10.5V3M10.5 3h3"/>',
    "latin": '<circle cx="12" cy="12" r="4"/>'
             '<path d="M12 2.5v2M12 19.5v2M2.5 12h2M19.5 12h2M5.3 5.3l1.4 1.4M17.3 17.3l1.4 1.4'
             'M5.3 18.7l1.4-1.4M17.3 6.7l1.4-1.4"/>',
    "none": '<path d="M20 14.5A8.5 8.5 0 1 1 9.5 4a6.5 6.5 0 0 0 10.5 10.5z"/>',
    # states
    "music": '<path d="M10 18V4l8 3"/><circle cx="7" cy="18" r="3"/>',
    "listening": '<path d="M3.5 15v-3a8.5 8.5 0 0 1 17 0v3"/>'
                 '<rect x="3.5" y="14" width="4" height="7" rx="1.5"/><rect x="16.5" y="14" width="4" height="7" rx="1.5"/>',
    "speech": '<path d="M4.5 5h15A1.5 1.5 0 0 1 21 6.5v9a1.5 1.5 0 0 1-1.5 1.5H11l-5 4v-4H4.5A1.5 1.5 0 0 1 3 15.5v-9'
              'A1.5 1.5 0 0 1 4.5 5z"/>',
    "screen": '<rect x="3" y="4" width="18" height="12" rx="2"/><path d="M8.5 20h7M12 16v4"/>',
    "ambient": '<rect x="3" y="4" width="18" height="12" rx="2"/><path d="M8.5 20h7M12 16v4"/>'
               '<path d="M12 7.2l.8 2 2 .8-2 .8-.8 2-.8-2-2-.8 2-.8z"/>',
}

_cache: dict = {}


def has_icon(name: str) -> bool:
    return name in _ICONS


def icon_pixmap(name: str, size: int, color: QColor, dpr: float = 1.0) -> QPixmap:
    """The named icon, tinted, at size x size logical pixels."""
    name = name if name in _ICONS else "music"
    key = (name, size, color.rgba(), round(dpr, 2))
    pm = _cache.get(key)
    if pm is None:
        svg = (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24" fill="none" '
               f'stroke="{color.name()}" stroke-opacity="{color.alphaF():.3f}" stroke-width="1.8" '
               f'stroke-linecap="round" stroke-linejoin="round">{_ICONS[name]}</svg>')
        px = max(1, round(size * dpr))
        pm = QPixmap(px, px)
        pm.fill(Qt.transparent)
        p = QPainter(pm)
        p.setRenderHint(QPainter.Antialiasing)
        QSvgRenderer(QByteArray(svg.encode())).render(p, QRectF(0, 0, px, px))
        p.end()
        pm.setDevicePixelRatio(dpr)
        _cache[key] = pm
    return pm


# =============================================================================== status pill
# state -> dot colour (None = accent colour, "" = no dot)
STATE_COLORS = {"sync": "#3fb950", "learning": None, "analysing": None, "seeking": "#e3a33b",
                "preview": "#58a6ff", "info": "", "idle": "#8b8b8b"}


class StatusPill(QWidget):
    """A small rounded pill: optional coloured state dot plus a short text.
    Hidden while its text is empty."""

    H = 22

    def __init__(self, parent=None):
        super().__init__(parent)
        self.text, self.state = "", "info"
        self._font = QFont("Segoe UI Variable Small", 9)
        self.setFixedHeight(self.H)
        self.setSizePolicy(QSizePolicy.Fixed, QSizePolicy.Fixed)
        self.hide()

    def set_status(self, text: str, state: str = "info"):
        if (text, state) == (self.text, self.state):
            return
        self.text, self.state = text, state
        self.setVisible(bool(text))
        self.setToolTip(text)
        self.updateGeometry()
        self.update()

    def _dot(self) -> QColor | None:
        c = STATE_COLORS.get(self.state, "")
        if c == "":
            return None
        return QColor(themeColor()) if c is None else QColor(c)

    def sizeHint(self):
        w = QFontMetricsF(self._font).horizontalAdvance(self.text) + 20 + (12 if self._dot() else 0)
        return QSize(int(min(w, 420)), self.H)

    def paintEvent(self, e):
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        dark = isDarkTheme()
        r = QRectF(0.5, 0.5, self.width() - 1, self.height() - 1)
        p.setPen(QColor(255, 255, 255, 22) if dark else QColor(0, 0, 0, 16))
        p.setBrush(QColor(255, 255, 255, 14) if dark else QColor(255, 255, 255, 150))
        p.drawRoundedRect(r, r.height() / 2, r.height() / 2)
        x = 10.0
        dot = self._dot()
        if dot is not None:
            halo = QColor(dot)
            halo.setAlpha(60)
            p.setPen(Qt.NoPen)
            p.setBrush(halo)
            p.drawEllipse(QRectF(x - 2, self.H / 2 - 5, 10, 10))
            p.setBrush(dot)
            p.drawEllipse(QRectF(x, self.H / 2 - 3, 6, 6))
            x += 12
        p.setFont(self._font)
        p.setPen(QColor(255, 255, 255, 205) if dark else QColor(0, 0, 0, 190))
        txt = QFontMetricsF(self._font).elidedText(self.text, Qt.ElideRight, self.width() - x - 9)
        p.drawText(QRectF(x, 0, self.width() - x - 8, self.H), Qt.AlignVCenter | Qt.AlignLeft, txt)


# =============================================================================== app icon
# "Neon R": the R of RAVE as one thick LED strip, magenta -> violet -> cyan, with
# the LEDs showing as brighter beads under the diffuser. Painted per size: small
# taskbar / tray sizes get a bolder plain stroke without glow or beads, so they
# stay crisp.
_ICON_STOPS = ((0.0, QColor("#ff3fb4")), (0.5, QColor("#9b5cff")), (1.0, QColor("#22e3ff")))


def _icon_color(t: float) -> QColor:
    t = max(0.0, min(1.0, t))
    for (a, ca), (b, cb) in zip(_ICON_STOPS, _ICON_STOPS[1:]):
        if t <= b:
            u = (t - a) / (b - a)
            return QColor(int(ca.red() + (cb.red() - ca.red()) * u), int(ca.green() + (cb.green() - ca.green()) * u),
                          int(ca.blue() + (cb.blue() - ca.blue()) * u))
    return QColor(_ICON_STOPS[-1][1])


def _r_path(S: float) -> QPainterPath:
    path = QPainterPath()
    path.moveTo(S * 0.34, S * 0.77)
    path.lineTo(S * 0.34, S * 0.25)
    path.lineTo(S * 0.52, S * 0.25)
    path.cubicTo(S * 0.74, S * 0.25, S * 0.74, S * 0.53, S * 0.52, S * 0.53)
    path.lineTo(S * 0.43, S * 0.53)
    path.lineTo(S * 0.66, S * 0.77)
    return path


def _tube_pen(S: float, width: float, alpha: int) -> QPen:
    g = QLinearGradient(S * 0.3, S * 0.2, S * 0.7, S * 0.8)
    for t, c in _ICON_STOPS:
        c = QColor(c)
        c.setAlpha(alpha)
        g.setColorAt(t, c)
    pen = QPen(g, S * width)
    pen.setCapStyle(Qt.RoundCap)
    pen.setJoinStyle(Qt.RoundJoin)
    return pen


def paint_app_icon(p: QPainter, S: int):
    small = S <= 24
    p.setRenderHint(QPainter.Antialiasing)
    tile = QPainterPath()
    m = S * (0.02 if small else 0.04)
    tile.addRoundedRect(QRectF(m, m, S - 2 * m, S - 2 * m), S * 0.22, S * 0.22)
    bg = QLinearGradient(0, 0, 0, S)
    bg.setColorAt(0, QColor("#1b1b24"))
    bg.setColorAt(1, QColor("#0b0b10"))
    p.fillPath(tile, bg)
    if not small:
        p.setPen(QPen(QColor(255, 255, 255, 30), max(1.0, S / 128)))
        p.setBrush(Qt.NoBrush)
        p.drawPath(tile)
    path = _r_path(S)
    p.setBrush(Qt.NoBrush)
    if small:
        p.setPen(_tube_pen(S, 0.15, 255))
        p.drawPath(path)
        return
    p.save()
    p.setClipPath(tile)
    for w, a in ((0.26, 22), (0.19, 40)):                 # soft neon glow
        p.setPen(_tube_pen(S, w, a))
        p.drawPath(path)
    p.restore()
    p.setPen(_tube_pen(S, 0.12, 255))                      # the strip itself
    p.drawPath(path)
    if S >= 48:                                            # LEDs under the diffuser
        p.setPen(Qt.NoPen)
        n = 16
        for i in range(n):
            t = (i + 0.5) / n
            c = QColor(_icon_color(t)).lighter(150)
            c.setAlpha(210)
            p.setBrush(c)
            p.drawEllipse(path.pointAtPercent(t), S * 0.022, S * 0.022)
    else:
        pen = QPen(QColor(255, 255, 255, 120), S * 0.03)   # bright core line
        pen.setCapStyle(Qt.RoundCap)
        pen.setJoinStyle(Qt.RoundJoin)
        p.setPen(pen)
        p.drawPath(path)


def app_icon() -> QIcon:
    icon = QIcon()
    for s in (16, 20, 24, 32, 40, 48, 64, 128, 256):
        pm = QPixmap(s, s)
        pm.fill(Qt.transparent)
        p = QPainter(pm)
        paint_app_icon(p, s)
        p.end()
        icon.addPixmap(pm)
    return icon
