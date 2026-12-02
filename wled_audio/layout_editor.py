"""Where the strips hang around the screen: drag them into place.

A picture of the screen with every strip as a bar next to the edge it follows, a bit like
arranging displays in Windows:

* drag a bar to another edge (bottom, top, left, right) or along its edge
* drag an end of a bar to make it cover more or less of that edge
* double-click a bar to mirror it (the dot marks LED 1)

The bars show the colours the strips are getting right now, so in Screen mode you can see
at once whether a strip follows the right part of the picture.
"""
from __future__ import annotations

import numpy as np
from PySide6.QtCore import QPointF, QRectF, Qt, Signal
from PySide6.QtGui import QColor, QFont, QImage, QPainter, QPainterPath, QPen
from PySide6.QtWidgets import QSizePolicy, QWidget
from qfluentwidgets import isDarkTheme, themeColor

EDGES = ("bottom", "top", "left", "right")
BAR = 14            # thickness of a bar (px)
GAP = 5             # between the screen and a bar, and between two bars on one edge
GRIP = 10           # the last px of a bar are its ends
MIN_LEN = 0.06      # shortest stretch of an edge a strip can cover
SNAP = 0.02


class StripLayout(QWidget):
    """Signals `moved(host, edge, start, end, mirror)` while a bar is dragged or mirrored."""
    moved = Signal(str, str, float, float, bool)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.items: list[dict] = []        # host, name, n, edge, a, b, mirror
        self.colours: dict = {}            # host -> (n, 3) uint8, in screen order (start -> end)
        self.aspect = 16 / 9
        self._drag = None                  # (host, "move" | "a" | "b", grab offset along the edge)
        self._hover = None
        self._bufs = []
        self.setMouseTracking(True)
        self.setMinimumHeight(250)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)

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
        self.moved.emit(it["host"], it["edge"], float(it["a"]), float(it["b"]), bool(it["mirror"]))
        self.update()

    def mousePressEvent(self, e):
        it, part = self.hit(e.position())
        if it is None or e.button() != Qt.MouseButton.LeftButton:
            return
        centre = (it["a"] + it["b"]) / 2
        self._drag = (it["host"], part, self.along(it["edge"], e.position()) - centre)

    def mouseMoveEvent(self, e):
        pos = e.position()
        if self._drag is None:
            it, part = self.hit(pos)
            self._hover = it["host"] if it else None
            if it is None:
                self.unsetCursor()
            elif part == "move":
                self.setCursor(Qt.CursorShape.SizeAllCursor)
            else:
                self.setCursor(Qt.CursorShape.SizeHorCursor if it["edge"] in ("bottom", "top")
                               else Qt.CursorShape.SizeVerCursor)
            self.update()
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

    def mouseDoubleClickEvent(self, e):
        it, _ = self.hit(e.position())
        if it is not None:
            it["mirror"] = not it["mirror"]
            self._drag = None
            self._emit(it)

    def leaveEvent(self, e):
        self._hover = None
        self.update()

    # ------------------------------------------------------------------ paint
    def paintEvent(self, e):
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        dark = isDarkTheme()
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
        f = QFont(self.font())
        f.setPixelSize(13)
        p.setFont(f)
        tip = ("Drag a strip to its edge\nDrag its ends to set what it covers\n"
               "Double-click to mirror (the dot is LED 1)") if self.items else "No strips connected yet"
        p.drawText(s.adjusted(20, 34, -20, -34), int(Qt.AlignmentFlag.AlignCenter), tip)
        self._bufs = []
        small = QFont(self.font())
        small.setPixelSize(11)
        p.setFont(small)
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
                p.setBrush(QColor(themeColor()))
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
            label = f"{it['name']} · {it['n']} LEDs" if it.get("n") else it["name"]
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
            p.drawText(box, int(flags), label)
