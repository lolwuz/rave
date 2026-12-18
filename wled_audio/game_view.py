"""The pad game's picture, drawn with QPainter into a texture that the visualizer's final pass
lays over the selected visualizer (shaders/final.frag, gameTex).

It is made of the wall's own stuff: notes, tails, the pads' line and the meter are lit tiles of
the wall's size, on a stretch of wall that fades to dark towards the line (no box, no frame).
The score and messages stand beside the lanes. In Play Along each pad shows its pitch.
The final pass adds glow and lets hits and show time light the wall itself (`bursts`, `show`).
One player has the middle; two players have a field each.
"""
from __future__ import annotations

import math

import numpy as np
from PySide6.QtCore import QRectF, Qt
from PySide6.QtGui import (QColor, QFont, QFontMetrics, QGuiApplication, QImage, QLinearGradient, QPainter,
                           QRadialGradient)

from .game import (GUIDED, CALIB_TAPS, DIFFS, DROPPED, FREESTYLE, GOOD, HOLDING, LEAD, LISTEN, METER_READY, MISSED, MODES,
                   NAMES, OK, PENDING, PERFECT, TOGETHER, Game, Player, lane_lut)

GAME_SIZE = (1296, 1080)           # the game's part of the picture: 1.2 x its height wide, in the middle
HIT_Y = 872.0                      # the line the notes are played on
TRAVEL = HIT_Y + 70.0              # a note comes in above the top edge...
TOP_Y = 60.0                       # ...and lights up as it comes down
MID_W = 500.0                      # how wide one player's lanes are
PANEL_W = 290.0                    # the room beside the lanes: everything that is text
TILE, PITCH = 30.0, 36.0           # a tile and the step to the next: the size of the wall's own tiles
AL = Qt.AlignmentFlag
WHITE = QColor(255, 255, 255)
GREY = QColor(120, 120, 128)
PITCH_NAMES = ("C", "C♯", "D", "D♯", "E", "F", "F♯", "G", "G♯", "A", "A♯", "B")
LESSONS = {
    LISTEN: ("Listen", "Watch the pads. No score for this pass."),
    TOGETHER: ("Together", "Play the riff with RAVE."),
    LEAD: ("Your lead", "Play the riff on your own."),
    FREESTYLE: ("Freestyle", "Only the last note counts."),
}
_FONTS: dict = {}


def lane_colours(palette_row: np.ndarray, n: int = 4) -> list[QColor]:
    """n colours from the show's palette (a row of 256 RGB bytes), bright enough to read."""
    out = []
    for i in lane_lut(n):
        c = palette_row[int(i), :3].astype(np.float32)
        c = c / max(40.0, float(c.max())) * 255.0
        c = 0.82 * c + 0.18 * 255.0
        out.append(QColor(int(min(255, c[0])), int(min(255, c[1])), int(min(255, c[2]))))
    return out


def _a(col: QColor, alpha: float) -> QColor:
    c = QColor(col)
    c.setAlphaF(min(1.0, max(0.0, alpha)))
    return c


class Field:
    """Where one player's lanes are."""

    def __init__(self, x0: float, lane_w: float, n: int, small: bool = False):
        self.x0, self.lw, self.n, self.small = x0, lane_w, n, small
        self.w = lane_w * n
        self.nt = 2 if small else 3                           # tiles in a note
        self.k = min(1.0, (lane_w - 10.0) / (self.nt * PITCH))  # (narrow lanes: smaller tiles)

    def cx(self, lane: int) -> float:
        return self.x0 + (lane + 0.5) * self.lw


class GameView:
    def __init__(self):
        self.img = QImage(*GAME_SIZE, QImage.Format.Format_RGBA8888_Premultiplied)
        self._score = [0.0, 0.0]
        self.bursts: list = []        # hits that light the wall: (engine time, x 0..1 of the picture's width here, strength)
        self.show = 0.0               # show time is on, 0..1

    @staticmethod
    def _font(px: int, weight=QFont.Weight.DemiBold) -> QFont:
        f = _FONTS.get((px, weight))
        if f is None:
            f = _FONTS[(px, weight)] = QFont(QGuiApplication.font())
            f.setPixelSize(px)
            f.setWeight(weight)
        return f

    # ------------------------------------------------------------------ tiles
    @staticmethod
    def _tile(qp: QPainter, cx: float, cy: float, size: float, col: QColor, alpha: float, hot: float = 0.0):
        """One lit tile: its colour, and a brighter heart like an LED behind glass."""
        if alpha <= 0.01:
            return
        qp.fillRect(QRectF(cx - size / 2, cy - size / 2, size, size), _a(col, alpha))
        core = size * 0.46
        qp.fillRect(QRectF(cx - core / 2, cy - core / 2, core, core), _a(WHITE, min(1.0, 0.30 + 0.6 * hot) * alpha))

    def _note(self, qp: QPainter, f: Field, cx: float, cy: float, col: QColor, alpha: float, scale: float = 1.0,
              hot: float = 0.0, glow: float = 1.0):
        """A note: a short row of tiles."""
        k = f.k * scale
        if glow > 0.0 and alpha > 0.05:               # its light on the dark around it
            r = PITCH * k * f.nt * 0.95
            gr = QRadialGradient(cx, cy, r)
            gr.setColorAt(0.0, _a(col, 0.42 * glow * alpha))
            gr.setColorAt(0.5, _a(col, 0.13 * glow * alpha))
            gr.setColorAt(1.0, _a(col, 0.0))
            qp.fillRect(QRectF(cx - r, cy - r * 0.75, 2 * r, 1.5 * r), gr)
        for i in range(f.nt):
            self._tile(qp, cx + (i - (f.nt - 1) / 2.0) * PITCH * k, cy, TILE * k, col, alpha, hot)

    def _tail(self, qp: QPainter, f: Field, cx: float, y0: float, y1: float, col: QColor, alpha: float,
              run: float | None = None):
        """A long note's tail from y0 (its end, up) to y1 (down): a column of tiles. run: light
        runs up it (while it is held)."""
        y0, y1 = max(y0, TOP_Y), min(y1, HIT_Y)
        k = f.k
        y, i = y1 - PITCH * k * 0.5, 0
        while y > y0:
            a = alpha * min(1.0, max(0.0, (y - TOP_Y) / 120.0 + 0.1))
            hot = 0.0
            if run is not None:
                wave = 0.5 + 0.5 * math.sin(run * 14.0 - i * 0.9)
                a *= 0.55 + 0.45 * wave
                hot = wave
            self._tile(qp, cx, y, TILE * k * 0.8, col, a, hot)
            y -= PITCH * k
            i += 1

    @staticmethod
    def _shade(qp: QPainter, x: float, y: float, w: float, h: float, alpha: float = 0.72, side: int = 0,
               feather: float = 46.0):
        """Soft dark for things to stand on: no edges. side: -1 / +1 = it thins out to the left /
        right (the far side of a panel), 0 = even."""
        g = QLinearGradient(x, 0, x + w, 0)
        a = int(255 * alpha)
        g.setColorAt(0.0, QColor(0, 0, 0, 0 if side < 0 else a))
        g.setColorAt(0.45 if side < 0 else 0.55, QColor(0, 0, 0, a))
        g.setColorAt(1.0, QColor(0, 0, 0, 0 if side > 0 else a))
        qp.fillRect(QRectF(x, y, w, h), g)
        steps = 8
        for i in range(steps):                            # the top and bottom thin out too
            qp.setOpacity((1.0 - (i + 0.5) / steps) ** 1.6)
            d = feather / steps
            qp.fillRect(QRectF(x, y - (i + 1) * d, w, d), g)
            qp.fillRect(QRectF(x, y + h + i * d, w, d), g)
        qp.setOpacity(1.0)

    @staticmethod
    def _floor(qp: QPainter, x: float, w: float, h: float):
        """The stretch of wall the notes come down: the wall fades towards the pads' line, and
        the sides thin out into the wall."""
        g = QLinearGradient(0, 0, 0, h)
        g.setColorAt(0.0, QColor(0, 0, 0, 140))
        g.setColorAt(0.4, QColor(0, 0, 0, 212))
        g.setColorAt(HIT_Y / h, QColor(0, 0, 0, 240))
        g.setColorAt(1.0, QColor(0, 0, 0, 215))
        qp.fillRect(QRectF(x, 0, w, h), g)
        steps, feather = 14, 70.0
        d = feather / steps
        for i in range(steps):
            qp.setOpacity((1.0 - (i + 0.5) / steps) ** 1.7)
            qp.fillRect(QRectF(x - (i + 1) * d, 0, d, h), g)
            qp.fillRect(QRectF(x + w + i * d, 0, d, h), g)
        qp.setOpacity(1.0)

    # ------------------------------------------------------------------ one player's lanes
    def _field(self, qp: QPainter, g: Game, p: Player, f: Field, now: float, T: float, cols: list, notes: bool):
        c = p.chart
        mode = c.mode if c is not None else g.mode
        # A Play Along hand change can fall between the last engine tick and
        # this frame. Show the pitches a free tap would play at this instant.
        pitches = g.pad_notes(T if mode == "along" else None) if mode in GUIDED and notes else None
        teaching = pitches is not None and g.teaching
        showing = p.show > 0
        beat = 0.5 + 0.5 * math.sin(now * 9.0)
        # every lane glows faintly in its colour towards the line; in show time the lanes fill with it
        for ln in range(f.n):
            top = TOP_Y if showing else HIT_Y - 300.0
            gl = QLinearGradient(0, top, 0, HIT_Y)
            gl.setColorAt(0.0, _a(cols[ln], 0.0))
            gl.setColorAt(1.0, _a(cols[ln], (0.20 + 0.12 * beat) if showing else 0.10))
            qp.fillRect(QRectF(f.x0 + ln * f.lw + 3, top, f.lw - 6, HIT_Y - top), gl)
        label_edge = HIT_Y + TILE * f.k / 2 + 7
        playing = notes and c is not None and len(c.t) > 0
        if playing:
            if pitches is not None:                         # late notes pass behind the pitch labels
                qp.save()
                qp.setClipRect(QRectF(0, 0, GAME_SIZE[0], label_edge))
            lead = c.lead
            if mode == "director":
                for start, _, part in c.sections:
                    if T < start < T + lead*.86:
                        y = HIT_Y - (start-T)/lead*TRAVEL
                        qp.setPen(WHITE)
                        qp.setFont(self._font(20))
                        qp.drawText(QRectF(f.x0+f.w+40, y-18, 180, 36), int(AL.AlignLeft | AL.AlignVCenter), part)
            a, b = np.searchsorted(c.bars, [T - 0.1, T + lead])
            for bt in c.bars[a:b]:
                y = HIT_Y - (bt - T) / lead * TRAVEL
                if y >= TOP_Y + 20:
                    qp.fillRect(QRectF(f.x0, y - 1, f.w, 2), QColor(255, 255, 255, 26))
            a, b = np.searchsorted(c.t, [T - 0.6 - c.max_dur, T + lead * 1.02])
            for i in range(a, b):
                st = int(c.state[i])
                ln = int(c.lane[i])
                cx = f.cx(ln)
                y = HIT_Y - (c.t[i] - T) / lead * TRAVEL
                big = bool(c.big[i])
                col = WHITE if big else cols[ln]
                near = min(1.0, max(0.0, (y - TOP_Y) / (HIT_Y - TOP_Y)))
                scale = 0.78 + 0.22 * near                         # a note grows a little as it comes
                alpha = min(1.0, max(0.0, (y - TOP_Y) / 120.0))
                # Two riffs may be on their way at once. Each keeps its own guide.
                stage = c.stage[i] if teaching else 0
                guide = 1.0
                if stage == LEAD:
                    guide = 0.52
                elif stage == FREESTYLE and not c.riff_last[i]:
                    guide = 0.42 if c.riff_first[i] else 0.14
                    scale *= 0.78
                alpha *= guide
                if i + 1 < b and c.t[i + 1] - c.t[i] < 1e-6 and st == PENDING and y > TOP_Y + 30:
                    # pads at once: a bar of light ties the notes together
                    x2 = f.cx(int(c.lane[i + 1]))
                    hb = (10.0 if big else 4.0) * scale
                    qp.fillRect(QRectF(min(cx, x2), y - hb / 2, abs(x2 - cx), hb), _a(WHITE, (0.9 if big else 0.5) * alpha))
                if c.dur[i] > 0:                               # a long note: its tail, as far as it still has to be held
                    y_end = HIT_Y - (c.t[i] + c.dur[i] - T) / lead * TRAVEL
                    hs = int(c.hold[i])
                    demo = stage == LISTEN and c.t[i] <= T < min(c.t[i] + c.dur[i], p.guide_until[ln])
                    if hs == HOLDING or demo:
                        self._tail(qp, f, cx, y_end, HIT_Y - PITCH * f.k * 0.5, col, 1.0, run=now)
                        self._note(qp, f, cx, HIT_Y, WHITE, 1.0, hot=1.0)
                        continue
                    if st == PENDING:
                        self._tail(qp, f, cx, y_end, y - PITCH * f.k * 0.5, col, 0.7 * guide)
                    elif hs == DROPPED or st == MISSED:
                        y_from = HIT_Y - (c.held[i] - T) / lead * TRAVEL
                        self._tail(qp, f, cx, y_end, min(y_from, HIT_Y), GREY, 0.35)
                if st == PENDING:
                    self._note(qp, f, cx, y, col, alpha, scale, hot=1.0 if (big or showing) else 0.0)
                elif st == MISSED and T - c.t[i] < 0.6:
                    self._note(qp, f, cx, y, GREY, 0.4 * (1.0 - (T - c.t[i]) / 0.6), glow=0.0)
            if pitches is not None:
                qp.restore()
        # the pads' line: dim tiles that wait, light up under your finger and flare on a hit
        labels = MODES[mode]["labels"]
        if mode == "band":
            labels = ("KICK", "SNARE", "HAT", "CRASH") if p.idx else ("D", "F", "J", "K")
        word = len(labels[0]) > 1
        # Center the two-pixel timing line on the Play Along note at its onset.
        line_y = HIT_Y - 1 if mode == "along" else label_edge
        qp.fillRect(QRectF(f.x0, line_y, f.w, 2), QColor(255, 255, 255, 50))
        for ln in range(f.n):
            cx = f.cx(ln)
            press = math.exp(-max(0.0, now - p.lane_press[ln]) / 0.10)
            self._note(qp, f, cx, HIT_Y, cols[ln], 0.22 + 0.5 * press, glow=press)
            t_hit, st = p.lane_hit[ln]
            if pitches is not None and p.lane_press[ln] > t_hit:    # free playing lights the wall without a judgement
                t_hit, st = p.lane_press[ln], PENDING
            age = now - t_hit
            if 0.0 <= age < 0.36:
                k = age / 0.36
                fade = (1.0 - k) ** 1.5
                strong = 1.0 if st == PERFECT else (0.7 if st == GOOD else 0.45)
                if st == PENDING:
                    strong = max(0.45, float(p.flash[ln]))
                beam = QLinearGradient(0, HIT_Y - 360.0 * strong, 0, HIT_Y)   # light shoots up the lane
                beam.setColorAt(0.0, _a(cols[ln], 0.0))
                beam.setColorAt(1.0, _a(WHITE if st == PERFECT else cols[ln], 0.40 * fade * strong))
                qp.fillRect(QRectF(cx - f.lw / 2 + 4, HIT_Y - 360.0 * strong, f.lw - 8, 360.0 * strong), beam)
                self._note(qp, f, cx, HIT_Y, WHITE if st == PERFECT else cols[ln], fade, 1.0 + 0.5 * k, hot=1.0, glow=2.0)
                self.bursts.append((t_hit, cx / GAME_SIZE[0], strong))
            if pitches is not None:
                midi = int(pitches[ln])
                qp.setPen(WHITE if press > 0.3 or cols[ln].value() < 175 else cols[ln].lighter(118))
                qp.setFont(self._font(32))
                qp.drawText(QRectF(cx - f.lw / 2, HIT_Y + 32, f.lw, 44), int(AL.AlignCenter),
                            f"{PITCH_NAMES[midi % 12]}{midi // 12 - 1}")
                qp.setPen(QColor(255, 255, 255, 180))
                qp.setFont(self._font(20))
                qp.drawText(QRectF(cx - f.lw / 2, HIT_Y + 78, f.lw, 30), int(AL.AlignCenter),
                            f"{ln + 1}/{ln + 5}  ·  {labels[ln]}")
                continue
            qp.setPen(QColor(255, 255, 255, 110))
            qp.setFont(self._font((12 if f.small else 15) if word else (20 if f.small else 24)))
            qp.drawText(QRectF(cx - f.lw / 2, HIT_Y + 34, f.lw, 40), int(AL.AlignCenter),
                        labels[ln] if not (f.small and p.idx == 1) else "B" + labels[ln])
            if mode == "band":
                qp.setPen(QColor(255,255,255,170))
                qp.setFont(self._font(16))
                qp.drawText(QRectF(cx-f.lw/2,HIT_Y+67,f.lw,24), int(AL.AlignCenter),
                            str(ln+1) if p.idx else "A"+str(ln+1))
            if mode in ("pads", "duel"):
                qp.setPen(QColor(255, 255, 255, 50))
                qp.setFont(self._font(14 if f.small else 16, QFont.Weight.Normal))
                qp.drawText(QRectF(cx - f.lw / 2, HIT_Y + 68, f.lw, 26), int(AL.AlignCenter), ("B" if p.idx == 1 else "") + str(ln + 5))
        # the show-time meter: a column of small tiles up the side of the lanes
        if mode in GUIDED and not playing:
            return
        mx = f.x0 + f.w + 12.0 if p.idx == len(g.players) - 1 else f.x0 - 12.0
        seg, n_seg = 17.0, 34
        lit = p.meter * n_seg
        pulse = 0.7 + 0.3 * math.sin(now * 10.0)
        mark = int(round(METER_READY * n_seg))
        for i in range(n_seg):
            y = HIT_Y + 10.0 - (i + 0.5) * seg
            on = i < lit
            if on:
                a = pulse if (showing or p.ready) else 0.5
            else:
                a = 0.16 if i == mark else 0.07
            qp.fillRect(QRectF(mx - 4, y - 6, 8, 12), _a(WHITE, a))

    # ------------------------------------------------------------------ beside the lanes
    def _info(self, qp: QPainter, g: Game, p: Player, x: float, side: int, now: float, T: float, cols: list, duel: bool):
        """One player's words: score, multiplier, the song, show time, the run and how the last
        hit was. side: -1 = left of the lanes (the text leans right, towards them), +1 = right."""
        c = p.chart
        playing = g.calib is None and c is not None and len(c.t) > 0
        if not (playing or (g.status == "paused" and c is not None and g.mode not in GUIDED)):
            return
        w, pad = PANEL_W, 18.0
        tx, tw = x + pad, w - 2 * pad
        al = AL.AlignRight if side < 0 else AL.AlignLeft
        flags = int(al | AL.AlignVCenter)
        self._shade(qp, x, 60, w, 250, side=side)
        i = p.idx
        self._score[i] += (p.score - self._score[i]) * 0.25
        if abs(p.score - self._score[i]) < 1.0:
            self._score[i] = float(p.score)
        qp.setPen(QColor(255, 255, 255, 245))
        qp.setFont(self._font(58))
        qp.drawText(QRectF(tx, 66, tw, 70), flags, f"{int(round(self._score[i])):,}".replace(",", " "))
        m = p.multiplier()
        qp.setPen(QColor(255, 255, 255, 230 if m > 1 else 90))
        qp.setFont(self._font(30))
        qp.drawText(QRectF(tx, 136, tw, 40), flags, f"× {m}")
        bar = tw * 0.62                                # how far into the song
        bx = tx + tw - bar if side < 0 else tx
        qp.fillRect(QRectF(bx, 188, bar, 3), QColor(255, 255, 255, 36))
        if c.end > 1.0:
            qp.fillRect(QRectF(bx, 188, bar * min(1.0, max(0.0, T / c.end)), 3), QColor(255, 255, 255, 190))
        small = self._font(18, QFont.Weight.Normal)
        qp.setFont(small)
        qp.setPen(QColor(255, 255, 255, 165))
        qp.drawText(QRectF(tx, 200, tw, 28), flags,
                    QFontMetrics(small).elidedText(("Bass · A" if i == 0 else "Drums · B") if g.mode == "band" else f"Player {i + 1}" if duel else c.title, Qt.TextElideMode.ElideRight, int(tw)))
        qp.setPen(QColor(255, 255, 255, 105))
        qp.setFont(self._font(16, QFont.Weight.Normal))
        qp.drawText(QRectF(tx, 226, tw, 26), flags,
                    "  ·  ".join(x for x in (g.playing(), DIFFS[c.diff]['name'], "practice" if g.loop is not None else "autoplay" if g.autoplay else "") if x))
        pulse = 0.7 + 0.3 * math.sin(now * 10.0)
        if g.mode == "band" and p.team > 1:
            line, alpha = "IN SYNC  × 2", 240
        elif g.mode == "harmony" and g._timeline and g._timeline.chords.at(T):
            line, alpha = g._timeline.chords.at(T).label, 235
        elif p.show > 0:
            line, alpha = "SHOW TIME  × 2", 245
        elif p.ready:
            line = "show time: " + ("it fires when full" if duel else ("any pad" if c.mode == "keys" else "a bank B pad"))
            alpha = int(110 + 130 * pulse)
        else:
            line, alpha = "", 0
        if line:
            qp.setPen(QColor(255, 255, 255, alpha))
            qp.setFont(self._font(18))
            qp.drawText(QRectF(tx, 266, tw, 30), flags, line)
        if not playing:
            return
        if p.combo >= 5:                             # the run
            self._shade(qp, x, 400, w, 120, side=side)
            qp.setPen(QColor(255, 255, 255, 235))
            qp.setFont(self._font(68))
            qp.drawText(QRectF(tx, 396, tw, 86), flags, str(p.combo))
            qp.setPen(QColor(255, 255, 255, 120))
            qp.setFont(self._font(16, QFont.Weight.Normal))
            qp.drawText(QRectF(tx, 482, tw, 26), flags, "in a row")
        jt, st, ln, err = p.judge                    # how the last hit was: a word level with the line, in its colour
        age = now - jt
        if 0.0 <= age < 0.6 and st in NAMES:
            fade = min(1.0, 2.5 * (1.0 - age / 0.6))
            col = {PERFECT: WHITE, GOOD: cols[min(ln, len(cols) - 1)], OK: QColor(190, 190, 196), MISSED: QColor(150, 120, 124)}[st]
            qp.setOpacity(fade)
            self._shade(qp, x, HIT_Y - 32, w, 64, alpha=0.6, side=side, feather=30.0)
            qp.setOpacity(1.0)
            qp.setPen(_a(col, fade))
            qp.setFont(self._font(int(26 + 8 * math.exp(-age / 0.05))))
            qp.drawText(QRectF(tx, HIT_Y - 28, tw, 40), flags, NAMES[st])
            if st in (GOOD, OK) and abs(err) > 0.04:
                qp.setPen(_a(col, 0.7 * fade))
                qp.setFont(self._font(16, QFont.Weight.Normal))
                qp.drawText(QRectF(tx, HIT_Y + 8, tw, 24), flags, "late" if err > 0 else "early")

    # ------------------------------------------------------------------ the whole picture
    def paint(self, g: Game, now: float, palette_row: np.ndarray) -> bytes:
        w, h = GAME_SIZE
        img = self.img
        img.fill(QColor(0, 0, 0, 0))
        qp = QPainter(img)
        qp.setRenderHint(QPainter.RenderHint.TextAntialiasing)
        self.bursts = []
        players = list(g.players)
        self.show = min(1.0, max([p.show for p in players] + [0.0]) * 2.0)
        n = MODES[g.mode]["lanes"]
        if players and players[0].chart is not None:
            n = players[0].chart.lanes
        cols = lane_colours(palette_row, n)
        T = g.time_at(now)
        duel = len(players) > 1
        if duel:
            fields = [Field(w / 2 - 18.0 - 304.0, 76.0, n, small=True), Field(w / 2 + 18.0, 76.0, n, small=True)]
        else:
            fields = [Field((w - MID_W) / 2, MID_W / n, n)]
        fx0, fx1 = fields[0].x0 - 22.0, fields[-1].x0 + fields[-1].w + 22.0
        self._floor(qp, fx0, fx1 - fx0, h)
        left = fx0 - 12.0 - PANEL_W                   # the room beside the lanes
        right = fx1 + 12.0
        notes = g.calib is None
        for p, f in zip(players, fields):
            self._field(qp, g, p, f, now, T, cols, notes)
        c = g.chart
        playing = c is not None and len(c.t) > 0
        lesson = g.lesson(T) if g.mode in GUIDED else None
        res = g.result
        show_res = res is not None and g.calib is None and (now - g.result_t < 9.0 or (not playing and g.mode not in GUIDED))
        if not (duel and show_res):
            for p, x, side in zip(players, (left, right), (-1, 1)):
                self._info(qp, g, p, x, side, now, T, cols, duel)
        if g.calib is not None:
            self._message(qp, right, "Tap any pad on the beat",
                          f"{max(0, CALIB_TAPS - len(g.calib['taps']))} more. Listen to the song, not the screen.")
        elif lesson is not None and c is g.chart:
            self._lesson(qp, right, c, T, cols, lesson)
        elif show_res:
            if len(res["players"]) > 1:
                for r in res["players"]:
                    first = r["player"] == 0
                    self._result(qp, r, left if first else right, -1 if first else 1, duel=True,
                                 head="BAND" if g.mode == "band" else "WINNER" if res["winner"] == r["player"] else "")
            else:
                self._result(qp, res["players"][0], right, 1, practice=res.get("practice", False))
        elif g.mode != "along" and g.status == "playing" and not playing and not g._ended:
            self._message(qp, right, "Free play" if g.mode in GUIDED else "Waiting for a part",
                          g.part_status())
        elif g.mode in GUIDED and (not playing or g.status == "paused"):
            self._message(qp, right, "Free play", "The guide is paused. You can still play the pads."
                          if g.status == "paused" else "Try your own riff. The guide starts when RAVE finds a saved melody.")
        elif playing and g.mode in GUIDED and g.running:
            upcoming = int(c.t.searchsorted(T))
            if upcoming < len(c.t) and c.t[upcoming] - T > c.lead and not any(i >= 0 for i in players[0].holding):
                self._message(qp, right, f"Back in {math.ceil(c.t[upcoming]-T)}s",
                              "Rest or add your own notes.")
        elif not playing:
            msg = {"waiting": ("Play a song RAVE knows", "Follow the notes as they reach the line."),
                   "unknown": ("First time RAVE hears this one", "Let it play through once. Next time it is a game."),
                   "paused": ("Paused", ""), "playing": ("That was the song", "The next one RAVE knows starts a new round.")
                   }.get(g.status, ("", ""))
            self._message(qp, right, *msg)
        text, t0 = g.note
        if text and 0.0 <= now - t0 < 3.5:
            a = min(1.0, (3.5 - (now - t0)) / 0.5)
            y = 560.0 if (duel or show_res or not playing) else 380.0
            qp.setOpacity(a)
            self._shade(qp, right, y, PANEL_W, 80, side=1)
            qp.setPen(QColor(255, 255, 255, 235))
            qp.setFont(self._font(20))
            qp.drawText(QRectF(right + 18, y, PANEL_W - 36, 80), int(AL.AlignLeft | AL.AlignVCenter | Qt.TextFlag.TextWordWrap), text)
            qp.setOpacity(1.0)
        qp.end()
        return bytes(img.constBits())[: w * h * 4]

    def _lesson(self, qp: QPainter, x: float, c, t: float, cols: list, lesson):
        riff, stage, upcoming = lesson
        title, action = LESSONS[stage]
        labels = MODES["along"]["labels"]
        if stage == FREESTYLE:
            lane = int(c.lane[riff.stop - 1])
            action += f"\nLand on {labels[lane]}  ·  Pad {lane + 1}"
        show_pattern = stage in (LISTEN, TOGETHER)
        rows = (riff.stop - riff.first + 7) // 8 if show_pattern else 0
        self._shade(qp, x, 60, PANEL_W, 208 + 52 * rows, side=1)
        tx, tw = x + 18, PANEL_W - 36
        flags = int(AL.AlignLeft | AL.AlignVCenter)
        qp.setPen(_a(WHITE, 0.72))
        qp.setFont(self._font(20))
        qp.drawText(QRectF(tx, 69, tw, 30), flags, f"Riff {riff.number}" + ("  ·  Up next" if upcoming else ""))
        qp.setPen(WHITE)
        qp.setFont(self._font(42))
        qp.drawText(QRectF(tx, 100, tw, 58), flags, title)
        for i, step in enumerate(LESSONS):
            qp.fillRect(QRectF(tx + 40 * i, 171, 34, 5), _a(WHITE, 0.95 if step == stage else 0.23))
        qp.setPen(_a(WHITE, 0.80))
        qp.setFont(self._font(21, QFont.Weight.Normal))
        qp.drawText(QRectF(tx, 194, tw, 62), int(AL.AlignLeft | AL.AlignTop | Qt.TextFlag.TextWordWrap), action)
        if not show_pattern:
            return
        # Show the entire fingering while learning, even if some of the notes
        # haven't entered the lanes yet. Let each key light for its actual length.
        for i in range(riff.first, riff.stop):
            lane = int(c.lane[i])
            row, col = divmod(i - riff.first, 8)
            dx, dy = tx + 30 * col, 257 + 52 * row
            active = c.t[i] <= t < c.t[i] + c.pad_map.gates[i]
            colour = cols[lane].lighter(124)
            qp.fillRect(QRectF(dx, dy, 26, 46), _a(colour, 1. if active else .18))
            qp.setPen(QColor(12, 12, 16) if active else WHITE)
            qp.setFont(self._font(20))
            qp.drawText(QRectF(dx, dy, 26, 24), int(AL.AlignCenter), labels[lane])
            if not active:
                qp.setPen(colour)
            qp.setFont(self._font(16))
            qp.drawText(QRectF(dx, dy + 23, 26, 20), int(AL.AlignCenter), str(lane + 1))

    def _message(self, qp: QPainter, x: float, head: str, sub: str):
        if not head:
            return
        w = PANEL_W
        self._shade(qp, x, 190, w, 230, side=1)
        qp.setPen(QColor(255, 255, 255, 240))
        qp.setFont(self._font(28))
        qp.drawText(QRectF(x + 18, 200, w - 36, 96), int(AL.AlignLeft | AL.AlignVCenter | Qt.TextFlag.TextWordWrap), head)
        qp.setPen(QColor(255, 255, 255, 150))
        qp.setFont(self._font(18, QFont.Weight.Normal))
        qp.drawText(QRectF(x + 18, 304, w - 36, 110), int(AL.AlignLeft | AL.AlignTop | Qt.TextFlag.TextWordWrap), sub)

    def _result(self, qp: QPainter, res: dict, x: float, side: int, duel: bool = False, head: str = "",
                practice: bool = False):
        w = PANEL_W
        tx, tw = x + 18.0, w - 36.0
        flags = int((AL.AlignRight if side < 0 else AL.AlignLeft) | AL.AlignVCenter)
        self._shade(qp, x, 150, w, 520, alpha=0.8, side=side)
        if head:
            qp.setPen(QColor(255, 255, 255, 240))
            qp.setFont(self._font(20))
            qp.drawText(QRectF(tx, 150, tw, 30), flags, head)
        qp.setPen(QColor(255, 255, 255, 245))
        qp.setFont(self._font(130))
        qp.drawText(QRectF(tx, 176, tw, 150), flags, res["grade"])
        qp.setFont(self._font(46))
        qp.drawText(QRectF(tx, 330, tw, 60), flags, f"{res['score']:,}".replace(",", " "))
        qp.setFont(self._font(17, QFont.Weight.Normal))
        qp.setPen(QColor(255, 255, 255, 165))
        if duel:
            line = f"Player {res['player'] + 1}"
        elif res["best"]:
            line = "New best"
        elif practice:
            line = "Practice: no best score"
        elif not res["whole"]:
            line = "Part of the song: no best score"
        else:
            line = f"Best: {res['old_best']:,}".replace(",", " ")
        qp.drawText(QRectF(tx, 392, tw, 28), flags, line)
        qp.drawText(QRectF(tx, 430, tw, 28), flags, f"{res['acc'] * 100:.0f} % on time  ·  {res['max_combo']} in a row")
        if res["holds"][1]:
            qp.drawText(QRectF(tx, 458, tw, 28), flags, f"{res['holds'][0]} of {res['holds'][1]} long notes held")
        cw = tw / 4.0
        for k, (st, name) in enumerate(((PERFECT, "perfect"), (GOOD, "good"), (OK, "ok"), (MISSED, "missed"))):
            qp.setPen(QColor(255, 255, 255, 235))
            qp.setFont(self._font(28))
            qp.drawText(QRectF(tx + k * cw, 510, cw, 44), int(AL.AlignCenter), str(res["counts"].get(st, 0)))
            qp.setPen(QColor(255, 255, 255, 120))
            qp.setFont(self._font(14, QFont.Weight.Normal))
            qp.drawText(QRectF(tx + k * cw, 552, cw, 24), int(AL.AlignCenter), name)
        if not duel:
            f = self._font(15, QFont.Weight.Normal)
            qp.setPen(QColor(255, 255, 255, 110))
            qp.setFont(f)
            qp.drawText(QRectF(tx, 600, tw, 26), flags,
                        QFontMetrics(f).elidedText(res["title"], Qt.TextElideMode.ElideRight, int(tw)))
            qp.drawText(QRectF(tx, 624, tw, 26), flags, f"{MODES[res['mode']]['name']}  ·  {DIFFS[res['diff']]['name']}")
