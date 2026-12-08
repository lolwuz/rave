"""The Controller page's side of the bridge: which control is picked, what it does, the
set-up, the recording, and the written list of everything. The page (ControllerPage.qml)
shows the `c_...` values and calls the slots; the picture of the controller is
items.ControllerView, which reads `sel` and `bank` from here."""
from __future__ import annotations


from PySide6.QtCore import QObject, Slot

from . import items
from .effects import EFFECTS
from .items import pad_id
from .midi import HITS, KNOBS, N_KNOBS, N_PADS, job_name, job_text
from .style import is_dark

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
LEARNABLE = ("pads", "knobs", "rec", "stop", "play")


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


class ControllerCtl(QObject):
    def __init__(self, backend, parent=None):
        super().__init__(parent)
        self.backend = backend
        self.engine = backend.engine
        self.settings = backend.settings
        self.midi = self.engine.midi
        self.sel = ("pads", 0)
        self.bank = 0
        self._jobs: list = []
        self._ref_key = None
        self._touch_seen = 0.0
        self._bank_seen = 0.0
        self._combo_open = False

    def _redraw(self):
        for it in items.each("controller"):
            it.update()

    # ------------------------------------------------------------------ actions
    def set_on(self, on: bool):
        if self.backend.run:
            if on:
                self.midi.start()
            else:
                self.midi.stop()
        self.backend.save()

    def _set_bank(self, b: int, by_hand=False):
        if self.bank != b:
            self.bank = b
            self.backend.live("c_bank", b)
            self._redraw()
        if by_hand and self.sel[0] == "pads":
            self.pick("pads", b * 8 + self.sel[1] % 8)

    @Slot(int)
    def setBank(self, b: int):
        self._set_bank(int(b), True)

    @Slot()
    def setup(self):
        if self.midi.learn:
            self.midi.learn = []
            return
        self.midi.begin_learn([("pads", i) for i in range(N_PADS)] + [("knobs", i) for i in range(N_KNOBS)])

    @Slot()
    def learnOne(self):
        kind, i = self.sel
        if self.midi.learn:
            self.midi.learn = []
        elif kind in LEARNABLE:
            self.midi.begin_learn([(kind, i)])

    @Slot()
    def reset(self):
        self.midi.learn = []
        self.midi.reset_map()
        self.midi.reset_live()
        self.pick(*self.sel)

    @Slot()
    def toggleRecording(self):
        self.midi.set_recording(not self.midi.recording)

    @Slot()
    def clearHits(self):
        self.midi.store.clear(self.midi.song_key)

    @Slot(bool)
    def setPlay(self, on: bool):
        self.midi.play = bool(on)
        self.backend.live("c_play", bool(on))

    @Slot(bool)
    def setComboOpen(self, on: bool):
        self._combo_open = bool(on)

    @Slot(str, int)
    def pick(self, kind: str, i: int):
        self.sel = (kind, i)
        if kind == "pads":
            self._set_bank(i // 8)
        L = self.backend.live
        L("c_sel_title", control_title(kind, i, self.midi))
        L("c_sel_text", control_text(kind, i, self.midi))
        if kind == "pads":
            jobs = list(HITS) + [f"look:{n}" for n in sorted(EFFECTS) if n != "Idle Glow"]
            names = [HITS[j][0] if j in HITS else f"Look: {j[5:]}" for j in jobs]
        elif kind == "knobs":
            jobs = list(KNOBS)
            names = [KNOBS[j][0] for j in jobs]
        else:
            jobs, names = [], []
        self._jobs = jobs
        L("c_jobs", names)
        cur = self.midi.map[kind][i]["job"] if jobs else ""
        L("c_job_index", jobs.index(cur) if cur in jobs else 0)
        L("c_learnable", kind in LEARNABLE)
        self._redraw()

    @Slot(int)
    def setJob(self, idx: int):
        kind, i = self.sel
        if kind not in ("pads", "knobs") or not 0 <= idx < len(self._jobs):
            return
        self.midi.set_job(kind, i, self._jobs[idx])
        self.backend.live("c_job_index", idx)
        self.backend.live("c_sel_title", control_title(kind, i, self.midi))
        self.backend.live("c_sel_text", control_text(kind, i, self.midi))

    # ------------------------------------------------------------------ refresh (from the UI timer)
    def refresh(self, slow: bool):
        m = self.midi
        L = self.backend.live
        self._redraw()
        # the control touched last on the controller shows its explanation
        kind, i, when = m.touched
        if kind and when > self._touch_seen and not self._combo_open:
            self._touch_seen = when
            if (kind, 0 if kind == "keys" else i) != self.sel and not m.learn:
                self.pick(kind, 0 if kind == "keys" else i)
        if kind == "pads" and m.bank != self.bank and when >= self._bank_seen:
            self._bank_seen = when
            self._set_bank(m.bank)
        if not slow:
            return
        if m.map_dirty:
            m.map_dirty = False
            self.backend.save()
            self.pick(*self.sel)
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
        L("c_status", st)
        if m.learn:
            part, i = m.learn[0]
            left = len(m.learn)
            what = (f"press pad {pad_id(i)}" + (" (switch the controller to pad bank B first)" if i == 8 else "")
                    if part == "pads" else f"turn knob {i + 1}" if part == "knobs" else f"press the {part} button")
            hint = f"Set-up: now {what}." + (f"  {left - 1} more after this one." if left > 1 else "")
            L("c_setup_text", "Stop set-up")
            if part in ("pads", "knobs") and self.sel != (part, i):
                self.pick(part, i)
        else:
            hint = ("Touch anything on the controller, or click it in the picture, to see what it does and "
                    "change it. If the wrong pad lights up, run Set up controller once.")
            L("c_setup_text", "Set up controller")
        L("c_learn_text", "Stop" if m.learn else "Learn")
        L("c_hint", hint)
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
        L("c_rec_text", rt)
        L("c_rec_btn", "Stop recording" if m.recording else "Record")
        L("c_clear_enabled", n > 0)
        L("c_play", bool(m.play))
        key = (str(m.map), is_dark())
        if key != self._ref_key:
            self._ref_key = key
            L("c_ref", self._reference())

    def _reference(self) -> str:
        m = self.midi
        dim = "#9aa0aa" if is_dark() else "#5f6672"

        def rows(rws):
            return "".join(f"<tr><td style='padding:2px 14px 2px 0; color:{dim}; white-space:nowrap'>{a}</td>"
                           f"<td style='padding:2px 14px 2px 0; white-space:nowrap'><b>{b}</b></td>"
                           f"<td style='padding:2px 0'>{c}</td></tr>" for a, b, c in rws)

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
