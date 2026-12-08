"""The Controller page: a picture of the MIDI controller that says what every pad, knob,
wheel and key does, lights up as you play, and lets you change it.

ControllerView paints the controller (pads with their job, knobs with their value, the
keys in their note colours); ControllerPanel puts the status, the set-up, the picked
control's details, the recording and a written list of everything around it."""
from __future__ import annotations

import time

from PySide6.QtCore import QPointF, QRectF, Qt, Signal
from PySide6.QtGui import QColor, QFont, QPainter, QPainterPath, QPen, QTransform
from PySide6.QtWidgets import QHBoxLayout, QSizePolicy, QVBoxLayout, QWidget
from qfluentwidgets import (BodyLabel, CaptionLabel, ComboBox, PrimaryPushButton, PushButton, SegmentedWidget,
                            StrongBodyLabel, SwitchButton, isDarkTheme, themeColor)

from .effects import EFFECTS
from .fonts import heading, num_font
from .midi import HITS, KNOBS, N_KEYS, N_KNOBS, N_PADS, job_name, job_text
from .palettes import CHROMA_COLORS

VW, VH = 1000.0, 452.0          # the picture is drawn in these units and scaled to the widget
PAD_TINT = {"blinder": "#ffc56e", "strobe": "#ffffff", "blackout": "#7d8594", "jets": "#aee4ff",
            "fireworks": "#ff5fb0", "mirror": "#cfd9ff", "shockwave": "#7affd4", "riser": "#ffe27a",
            "sweep": "#ff8a4c", "flash": "#c77dff", "glitter": "#f4f4ff", "lightning": "#8fb8ff",
            "colours": "#b388ff", "record": "#ff4d4d", "none": "#555b66"}
LOOK_TINT = "#4cc2ff"
WHEEL_TEXT = {
    "pitch": ("Pitch wheel", "Moves the follow spot along the strip, left and right of the middle. "
                             "A joystick's left / right does the same."),
    "mod": ("Mod wheel", "Opens the follow spot: a little for a tight spot, all the way for a wide warm wash. "
                         "At zero the spot is off."),
    "keys": ("Keys", "A light piano. The lowest key is the left end of the strip and the highest the right end. "
                     "Every note has its own colour (the same note is the same colour in every octave), a harder "
                     "touch is brighter, and the light fades when you let go. A sustain pedal holds it."),
    "rec": ("Record", "Starts and stops recording. While it is on, the hits and looks you play on the pads are "
                      "saved at their place in the song, and RAVE plays them for you the next time."),
    "stop": ("Stop", "Stops recording."),
    "play": ("Play", "Switches the playback of recorded hits on or off."),
}
BLACK = (1, 3, 6, 8, 10)


def pad_id(i: int) -> str:
    return f"{'AB'[i // 8]}{i % 8 + 1}"


def control_title(kind: str, i: int, midi) -> str:
    if kind == "pads":
        return f"Pad {pad_id(i)}  ·  {job_name(midi.map['pads'][i]['job'])}"
    if kind == "knobs":
        return f"Knob {i + 1}  ·  {job_name(midi.map['knobs'][i]['job'])}"
    return WHEEL_TEXT[kind][0]


def control_text(kind: str, i: int, midi) -> str:
    if kind in ("pads", "knobs"):
        return job_text(midi.map[kind][i]["job"])
    return WHEEL_TEXT[kind][1]


class ControllerView(QWidget):
    picked = Signal(str, int)

    def __init__(self, midi, director, parent=None):
        super().__init__(parent)
        self.midi, self.director = midi, director
        self.sel = ("pads", 0)
        self.bank = 0
        self._hits: list = []           # (QRectF in picture units, kind, index)
        self._xf = QTransform()
        self.setMinimumHeight(330)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
        self.setCursor(Qt.PointingHandCursor)

    def hasHeightForWidth(self):
        return True

    def heightForWidth(self, w: int) -> int:
        return int(max(330, min(520, w * VH / VW)))

    def resizeEvent(self, e):
        self.setFixedHeight(self.heightForWidth(self.width()))

    def mousePressEvent(self, e):
        inv, ok = self._xf.inverted()
        if not ok:
            return
        pt = inv.map(e.position())
        for r, kind, i in self._hits:
            if r.contains(pt):
                self.sel = (kind, i)
                self.picked.emit(kind, i)
                self.update()
                return

    # ------------------------------------------------------------------ painting
    def _font(self, size: float, bold=False) -> QFont:
        f = QFont(self.font())
        f.setPixelSize(max(1, int(round(size))))
        f.setWeight(QFont.DemiBold if bold else QFont.Normal)
        return f

    def paintEvent(self, e):
        m = self.midi
        dark = isDarkTheme()
        ink = QColor(255, 255, 255) if dark else QColor(20, 20, 24)
        dim = QColor(ink)
        dim.setAlpha(150)
        faint = QColor(ink)
        faint.setAlpha(34)
        accent = QColor(themeColor())
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        s = min(self.width() / VW, self.height() / VH)
        self._xf = QTransform().translate((self.width() - VW * s) / 2, (self.height() - VH * s) / 2).scale(s, s)
        p.setTransform(self._xf)
        self._hits = []

        body = QPainterPath()
        body.addRoundedRect(QRectF(1, 1, VW - 2, VH - 2), 22, 22)
        p.fillPath(body, QColor(255, 255, 255, 9) if dark else QColor(255, 255, 255, 170))
        p.setPen(QPen(faint, 1))
        p.drawPath(body)

        def selected(kind, i=0):
            return self.sel == (kind, i) or (kind == "keys" and self.sel[0] == "keys")

        def outline(r: QRectF, kind, i=0, radius=10.0):
            self._hits.append((QRectF(r), kind, i))
            if selected(kind, i):
                p.setPen(QPen(accent, 2.4))
                p.setBrush(Qt.NoBrush)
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
            c = QColor(accent)
            c.setAlpha(int(110 + 145 * min(1.0, lit)))
            p.setPen(Qt.NoPen)
            p.setBrush(c)
            p.drawRoundedRect(QRectF(x + 4, 38 + val * 126, 26, 16), 5, 5)
            p.setPen(ink)
            p.setFont(self._font(11, True))
            p.drawText(QRectF(x - 12, 190, 58, 16), Qt.AlignCenter, name)
            p.setPen(dim)
            p.setFont(self._font(10.5))
            p.drawText(QRectF(x - 12, 206, 58, 30), Qt.AlignHCenter | Qt.AlignTop, cap)
            outline(QRectF(x - 8, 30, 50, 206), kind)

        # ---- pads (the bottom row is 1-4, the top row 5-8, as on the controller)
        d = self.director
        for k in range(8):
            i = self.bank * 8 + k
            col, row = k % 4, 0 if k >= 4 else 1
            r = QRectF(146 + col * 97, 30 + row * 105, 89, 97)
            job = m.map["pads"][i]["job"]
            tint = QColor(PAD_TINT.get(job, LOOK_TINT if job.startswith("look:") else accent.name()))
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
            p.drawText(r.adjusted(8, 6, -6, 0), Qt.AlignLeft | Qt.AlignTop, pad_id(i))
            if job.startswith("look:"):
                p.drawText(r.adjusted(8, 6, -8, 0), Qt.AlignRight | Qt.AlignTop, "LOOK")
            p.setPen(QColor(20, 20, 24) if on_light else ink)
            name, size = job_name(job), 13.5
            p.setFont(self._font(size, True))
            widest = max(p.fontMetrics().horizontalAdvance(w) for w in name.split())
            if widest > 75:                                   # a long word (Kaleidoscope) is set smaller
                p.setFont(self._font(size * 75 / widest, True))
            p.drawText(r.adjusted(7, 22, -7, -6), Qt.AlignCenter | Qt.TextWordWrap, name)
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
            p.setFont(self._font(11, True))
            p.drawText(r, Qt.AlignCenter, text)
            outline(r, kind, 0, 8)
        p.setPen(dim)
        p.setFont(self._font(10.5))
        p.drawText(QRectF(540, 178, 88, 54), Qt.AlignHCenter | Qt.AlignTop | Qt.TextWordWrap,
                   f"showing\npad bank {'AB'[self.bank]}")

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
            p.setBrush(Qt.NoBrush)
            p.setPen(QPen(faint, 4, Qt.SolidLine, Qt.RoundCap))
            p.drawArc(arc, 225 * 16, -270 * 16)
            if job != "none":
                c = QColor(accent)
                c.setAlpha(int(170 + 85 * touch))
                p.setPen(QPen(c, 4, Qt.SolidLine, Qt.RoundCap))
                if job in ("hue", "timing"):                       # these turn both ways from the middle
                    p.drawArc(arc, 90 * 16, int(-270 * 16 * (v - 0.5)))
                else:
                    p.drawArc(arc, 225 * 16, int(-270 * 16 * v))
            p.setPen(ink)
            p.setFont(num_font(8.5))
            p.drawText(QRectF(cx - 27, cy - 10, 54, 20), Qt.AlignCenter, m.knob_text(i))
            p.setFont(self._font(12, True))
            p.drawText(QRectF(cx - 44, cy + 34, 88, 18), Qt.AlignCenter, job_name(job))
            p.setPen(dim)
            p.setFont(num_font(8))
            p.drawText(QRectF(cx - 44, cy - 46, 22, 14), Qt.AlignLeft | Qt.AlignVCenter, str(i + 1))
            outline(QRectF(cx - 42, cy - 44, 84, 98), "knobs", i, 12)

        # ---- keys
        x0, y0, kw, kh = 30.0, 262.0, (VW - 60) / 22.0, 138.0
        lit = {n - m.key_lo: (k[2], n) for n, k in m.keys.items()}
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
        p.setFont(self._font(11.5))
        p.drawText(QRectF(x0, y0 + kh + 8, 300, 18), Qt.AlignLeft | Qt.AlignVCenter, "◀  left end of the strip")
        p.drawText(QRectF(VW - 330, y0 + kh + 8, 300, 18), Qt.AlignRight | Qt.AlignVCenter,
                   "right end of the strip  ▶")
        p.setPen(ink)
        p.drawText(QRectF(x0, y0 + kh + 8, VW - 60, 18), Qt.AlignCenter,
                   "KEYS: a light piano  ·  each key a place on the strip  ·  the note is the colour")


class ControllerPanel(QWidget):
    """Everything on the Controller page. card: the app's glass Card class."""

    def __init__(self, engine, settings: dict, card, save, parent=None):
        super().__init__(parent)
        self.engine, self.settings, self.save = engine, settings, save
        self.midi = engine.midi
        self._sel_t = 0.0
        self._ref_key = None
        self._filling = False
        v = QVBoxLayout(self)
        v.setContentsMargins(0, 0, 0, 0)
        v.setSpacing(14)

        # status and set-up
        top = QHBoxLayout()
        top.setSpacing(10)
        self.status = BodyLabel("", self)
        top.addWidget(self.status, 1)
        self.bank_seg = SegmentedWidget(self)
        for k, text in (("0", "Bank A"), ("1", "Bank B")):
            self.bank_seg.addItem(k, text, onClick=lambda *_, b=int(k): self._set_bank(b, True))
        self.bank_seg.setCurrentItem("0")
        top.addWidget(self.bank_seg)
        self.setup_btn = PushButton("Set up controller", self)
        self.setup_btn.setToolTip("Press every pad and turn every knob once, in order, so RAVE knows which is which")
        self.setup_btn.clicked.connect(self._setup)
        top.addWidget(self.setup_btn)
        self.reset_btn = PushButton("Reset", self)
        self.reset_btn.setToolTip("Back to the standard layout and jobs; knobs back to neutral")
        self.reset_btn.clicked.connect(self._reset)
        top.addWidget(self.reset_btn)
        self.on_sw = SwitchButton(self)
        self.on_sw.setChecked(bool(settings.get("midi", True)))
        self.on_sw.checkedChanged.connect(self._set_on)
        top.addWidget(self.on_sw)
        v.addLayout(top)
        self.hint = CaptionLabel("", self)
        self.hint.setWordWrap(True)
        v.addWidget(self.hint)

        self.view = ControllerView(self.midi, engine.director, self)
        self.view.picked.connect(self._picked)
        v.addWidget(self.view)

        # the picked control
        c = card(None, self)
        row = QHBoxLayout()
        row.setSpacing(12)
        col = QVBoxLayout()
        col.setSpacing(4)
        self.sel_title = heading(StrongBodyLabel("", c))
        self.sel_text = BodyLabel("", c)
        self.sel_text.setWordWrap(True)
        col.addWidget(self.sel_title)
        col.addWidget(self.sel_text)
        row.addLayout(col, 1)
        self.job_combo = ComboBox(c)
        self.job_combo.setMinimumWidth(190)
        self.job_combo.currentIndexChanged.connect(self._job_changed)
        row.addWidget(self.job_combo, 0, Qt.AlignVCenter)
        self.learn_btn = PushButton("Learn", c)
        self.learn_btn.setToolTip("Then press the pad or turn the knob on the controller that should do this")
        self.learn_btn.clicked.connect(self._learn_one)
        row.addWidget(self.learn_btn, 0, Qt.AlignVCenter)
        c.box.addLayout(row)
        v.addWidget(c)

        # recording
        c = card("Record your hits into the song", self)
        row = QHBoxLayout()
        row.setSpacing(12)
        self.rec_btn = PrimaryPushButton("Record", c)
        self.rec_btn.clicked.connect(lambda: self.midi.set_recording(not self.midi.recording))
        row.addWidget(self.rec_btn, 0, Qt.AlignVCenter)
        self.rec_text = BodyLabel("", c)
        self.rec_text.setWordWrap(True)
        row.addWidget(self.rec_text, 1)
        self.clear_btn = PushButton("Clear this song's hits", c)
        self.clear_btn.clicked.connect(lambda: self.midi.store.clear(self.midi.song_key))
        row.addWidget(self.clear_btn, 0, Qt.AlignVCenter)
        row.addWidget(BodyLabel("Play back", c), 0, Qt.AlignVCenter)
        self.play_sw = SwitchButton(c)
        self.play_sw.setChecked(True)
        self.play_sw.checkedChanged.connect(lambda on: setattr(self.midi, "play", bool(on)))
        row.addWidget(self.play_sw, 0, Qt.AlignVCenter)
        c.box.addLayout(row)
        v.addWidget(c)

        # everything written out
        c = card("What everything does", self)
        self.ref = BodyLabel("", c)
        self.ref.setTextFormat(Qt.RichText)
        self.ref.setWordWrap(True)
        c.box.addWidget(self.ref)
        v.addWidget(c)
        v.addStretch(1)
        self._picked("pads", 0)

    # ------------------------------------------------------------------ actions
    def _set_on(self, on: bool):
        self.settings["midi"] = bool(on)
        if on:
            self.midi.start()
        else:
            self.midi.stop()
        self.save()

    def _set_bank(self, b: int, by_hand=False):
        if self.view.bank != b:
            self.view.bank = b
            self.bank_seg.setCurrentItem(str(b))
            self.view.update()
        if by_hand and self.view.sel[0] == "pads":
            self._picked("pads", b * 8 + self.view.sel[1] % 8)

    def _setup(self):
        if self.midi.learn:
            self.midi.learn = []
            return
        self.midi.begin_learn([("pads", i) for i in range(N_PADS)] + [("knobs", i) for i in range(N_KNOBS)])

    def _learn_one(self):
        kind, i = self.view.sel
        if self.midi.learn:
            self.midi.learn = []
        elif kind in ("pads", "knobs", "rec", "stop", "play"):
            self.midi.begin_learn([(kind, i)])

    def _reset(self):
        self.midi.learn = []
        self.midi.reset_map()
        self.midi.reset_live()
        self._picked(*self.view.sel)

    def _picked(self, kind: str, i: int):
        self._sel_t = time.perf_counter()
        self.view.sel = (kind, i)
        if kind == "pads":
            self._set_bank(i // 8)
        self.sel_title.setText(control_title(kind, i, self.midi))
        self.sel_text.setText(control_text(kind, i, self.midi))
        self._filling = True
        self.job_combo.clear()
        if kind == "pads":
            jobs = list(HITS) + [f"look:{n}" for n in sorted(EFFECTS) if n != "Idle Glow"]
            names = [HITS[j][0] if j in HITS else f"Look: {j[5:]}" for j in jobs]
        elif kind == "knobs":
            jobs = list(KNOBS)
            names = [KNOBS[j][0] for j in jobs]
        else:
            jobs, names = [], []
        self._jobs = jobs
        self.job_combo.addItems(names)
        if jobs:
            cur = self.midi.map[kind][i]["job"]
            self.job_combo.setCurrentIndex(jobs.index(cur) if cur in jobs else 0)
        self.job_combo.setVisible(bool(jobs))
        self.learn_btn.setVisible(kind in ("pads", "knobs", "rec", "stop", "play"))
        self._filling = False
        self.view.update()

    def _job_changed(self, idx: int):
        kind, i = self.view.sel
        if self._filling or kind not in ("pads", "knobs") or not 0 <= idx < len(self._jobs):
            return
        self.midi.set_job(kind, i, self._jobs[idx])
        self.sel_title.setText(control_title(kind, i, self.midi))
        self.sel_text.setText(control_text(kind, i, self.midi))

    # ------------------------------------------------------------------ refresh (from the UI timer)
    def refresh(self, slow: bool):
        m = self.midi
        self.view.update()
        # the control touched last on the controller shows its explanation
        kind, i, when = m.touched
        if kind and when > getattr(self, "_touch_seen", 0.0) and not self.job_combo.hasFocus():
            self._touch_seen = when
            if (kind, 0 if kind == "keys" else i) != self.view.sel and not m.learn:
                self._picked(kind, 0 if kind == "keys" else i)
        if kind == "pads" and m.bank != self.view.bank and when >= getattr(self, "_bank_seen", 0.0):
            self._bank_seen = when
            self._set_bank(m.bank)
        if not slow:
            return
        if m.map_dirty:
            m.map_dirty = False
            self.save()
            self._picked(*self.view.sel)
        devs = [d for d in m.devices if not d.upper().startswith("MIDIIN")]
        if not self.settings.get("midi", True):
            st = "The controller is switched off."
        elif devs:
            st = f"<span style='color:#3fb950'>&#9679;</span>&nbsp; {', '.join(devs)} connected"
            if m.last_src:
                st += f"<span style='color:#8b8b8b'> &nbsp;·&nbsp; last touched: {m.last_src}</span>"
        else:
            st = "<span style='color:#8b8b8b'>&#9679;</span>&nbsp; No MIDI controller found. Plug one in: " \
                 "it is picked up by itself."
        if self.status.text() != st:
            self.status.setText(st)
        if m.learn:
            part, i = m.learn[0]
            left = len(m.learn)
            what = (f"press pad {pad_id(i)}" + (" (switch the controller to pad bank B first)" if i == 8 else "")
                    if part == "pads" else f"turn knob {i + 1}" if part == "knobs" else f"press the {part} button")
            hint = f"Set-up: now {what}." + (f"  {left - 1} more after this one." if left > 1 else "")
            self.setup_btn.setText("Stop set-up")
            if part in ("pads", "knobs") and self.view.sel != (part, i):
                self._picked(part, i)
        else:
            hint = ("Touch anything on the controller, or click it in the picture, to see what it does and "
                    "change it. If the wrong pad lights up, run Set up controller once.")
            self.setup_btn.setText("Set up controller")
        self.learn_btn.setText("Stop" if m.learn else "Learn")
        if self.hint.text() != hint:
            self.hint.setText(hint)
        # recording
        n = len(m.store.get(m.song_key)) if m.song_key else 0
        title = self.engine.director.song_title or "this song"
        if m.recording and (not m.song_key or m.song_t is None):
            rt = "Recording is on, but RAVE doesn't know where in the song it is yet. It needs a song it has " \
                 "learned, or a player that reports its position (Spotify does)."
        elif m.recording:
            rt = f"Recording into {title}. Play the pads; press Record again to stop.  {n} hits saved."
        elif n:
            rt = f"{n} recorded hits for {title}. They play by themselves every time it comes on."
        else:
            rt = "Nothing recorded for this song yet. Press Record (here or on the controller) and play the pads."
        if self.rec_text.text() != rt:
            self.rec_text.setText(rt)
        self.rec_btn.setText("Stop recording" if m.recording else "Record")
        self.clear_btn.setEnabled(n > 0)
        if self.play_sw.isChecked() != m.play:
            self.play_sw.setChecked(m.play)
        key = (str(m.map), isDarkTheme())
        if key != self._ref_key:
            self._ref_key = key
            self.ref.setText(self._reference())

    def _reference(self) -> str:
        m = self.midi
        dim = "#9aa0aa" if isDarkTheme() else "#5f6672"

        def rows(items):
            return "".join(f"<tr><td style='padding:2px 14px 2px 0; color:{dim}; white-space:nowrap'>{a}</td>"
                           f"<td style='padding:2px 14px 2px 0; white-space:nowrap'><b>{b}</b></td>"
                           f"<td style='padding:2px 0'>{c}</td></tr>" for a, b, c in items)
        def pad_text(job):          # what a look does once is in the heading; here: what it looks like
            cls = EFFECTS.get(job[5:]) if job.startswith("look:") else None
            return cls.description if cls else job_text(job)
        pads = [(f"Pad {pad_id(i)}", job_name(c["job"]), pad_text(c["job"])) for i, c in enumerate(m.map["pads"])]
        knobs = [(f"Knob {i + 1}", job_name(c["job"]), job_text(c["job"])) for i, c in enumerate(m.map["knobs"])]
        rest = [("Keys", "Light piano", WHEEL_TEXT["keys"][1]),
                ("Mod wheel", "Follow spot", WHEEL_TEXT["mod"][1]),
                ("Pitch wheel", "Move the spot", WHEEL_TEXT["pitch"][1]),
                ("Rec button", "Record", WHEEL_TEXT["rec"][1]),
                ("Stop button", "Stop", WHEEL_TEXT["stop"][1]),
                ("Play button", "Playback", WHEEL_TEXT["play"][1])]
        head = lambda t: f"<tr><td colspan='3' style='padding:10px 0 4px 0'><b>{t}</b></td></tr>"
        return ("<table cellspacing='0' cellpadding='0'>"
                + head("Pads, bank A: effects you play on top of the show (harder = bigger, hold = longer)")
                + rows(pads[:8])
                + head("Pads, bank B: pick a look (it starts on the next bar line and stays until the song's "
                       "next part)") + rows(pads[8:])
                + head("Knobs") + rows(knobs)
                + head("Keys, wheels and buttons") + rows(rest)
                + head("Pad game (the Pad game page)")
                + rows([("Pads A1 – A4", "The four lanes", "While the game is on, bank A plays it instead of its "
                         "effects: hit a lane's pad when its note reaches the line, and keep it down for a note with a tail."),
                        ("Pads A5 – A8", "The same lanes", "A second row for the other hand: pad 5 is lane 1, "
                         "pad 8 is lane 4."),
                        ("Pads, bank B", "Show time", "While the game is on, any bank B pad fires show time "
                         "when the meter is at least half full. With two players bank B is the second player."),
                        ("Keys", "Five lanes", "In the game's Keys mode: C, D, E, F and G of any octave.")])
                + "</table>")
