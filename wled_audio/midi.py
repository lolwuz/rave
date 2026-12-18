"""A MIDI controller plays along with the show (made for an Akai MPK mini Plus; any
controller with pads, knobs and keys works after "Set up controller").

  * pads    effects you play on top of the show (blinder, strobe, blackout, CO2 jets,
            fireworks, mirror ball, shockwave, riser...: harder = bigger, hold = longer), and
            bank B picks a look
  * knobs   brightness, colour, speed, smoothness, hue shift, wash, strobe rate, light timing
  * keys    a light piano: each key is a place on the strip, its colour the note
  * wheels  mod wheel opens a follow spot, pitch wheel (or joystick) moves it
  * record  the hits you play are saved at their place in the song and played back next time

MidiInput reads every MIDI input through Windows' own winmm (no extra package), Controller
turns the messages into light and LiveLayer state, PerformanceStore keeps the recorded hits.
Everything in Controller runs on the engine thread; the UI only reads its state.
"""
from __future__ import annotations

import bisect
import ctypes
import json
import math
import os
import threading
import time
from collections import deque

import numpy as np

from .effects import EFFECTS, WARM_WHITE, gauss
from .game import KEY_LANES
from .hits import HIT_FX
from .palettes import CHROMA_COLORS

PERF_FILE = os.path.join(os.environ.get("APPDATA", os.path.expanduser("~")), "WLEDAudio", "performances.json")

# ------------------------------------------------------------------ what a control can do
HITS = {
    "blinder": ("Blinder", "Warm white blinders. Hit harder for brighter; hold to keep them up"),
    "strobe": ("Strobe", "White strobe for as long as you hold the pad (off while strobes are switched off)"),
    "blackout": ("Blackout", "Everything goes dark until you let go"),
    "jets": ("CO2 jets", "Four cold white plumes punch up, roar while you hold and drift apart into mist"),
    "fireworks": ("Fireworks", "A shell bursts at once: a white core, then sparks in the song's colours. "
                               "Hold for a finale, burst after burst"),
    "mirror": ("Mirror ball", "Glinting dots drift across the whole strip while you hold; harder = a faster ball"),
    "shockwave": ("Shockwave", "A ring of light bursts out of the middle to both ends. Hold for wave after wave"),
    "riser": ("Riser", "Hold to wind up: light climbs in from the ends, flickering faster and whiter. "
                       "Let go and it goes off in a white flash, as big as the wind-up"),
    "sweep": ("Sweep", "A beam races across the strip with a tail of light, the other way every hit. "
                       "Hold and it keeps bouncing"),
    "flash": ("Colour flash", "The whole strip flashes in the song's main colour; hold to keep it"),
    "glitter": ("Glitter", "White glitter over everything while you hold; harder = denser"),
    "lightning": ("Lightning", "A stretch of the strip flickers blue-white and is gone. Hold and it keeps striking"),
    "next": ("Next look (show)", "Another effect for this part of the song (remembered for the song)"),
    "hold": ("Hold look (show)", "Keeps the look that is playing until you press again"),
    "colours": ("New colours (show)", "Another palette for this song (remembered for the song)"),
    "record": ("Record", "Starts and stops recording your hits into this song"),
    "none": ("Nothing", "This pad does nothing"),
}
RECORDED = ("blinder", "strobe", "blackout") + tuple(HIT_FX)   # plus every look
# job: (name, what it does, settings key or None (live), lowest, highest, how to show it)
KNOBS = {
    "brightness": ("Brightness", "Overall brightness of the lights", "brightness", 0.05, 1.0, "{:.0%}"),
    "saturation": ("Colour", "From pastel to vivid", "saturation", 0.3, 1.5, "{:.0%}"),
    "speed": ("Speed", "How fast the effects move", "speed", 0.4, 2.0, "{:.1f}×"),
    "smoothness": ("Smoothness", "Hard LED edges or soft stage lamps", "smoothness", 0.0, 1.0, "{:.0%}"),
    "hue": ("Hue shift", "Turns all the show's colours around the colour wheel", None, -0.5, 0.5, "{:+.0f}°"),
    "wash": ("Wash", "A floor of the song's colour under the show", None, 0.0, 1.0, "{:.0%}"),
    "strobe_rate": ("Strobe rate", "How fast the strobe pad flashes", None, 4.0, 14.0, "{:.0f} Hz"),
    "timing": ("Timing", "Lights earlier or later, set by ear", "sync_ms", -150.0, 150.0, "{:+.0f} ms"),
    "game_timing": ("Game timing", "Pad game: the notes earlier or later, until they land on what you hear",
                    "game_offset_ms", -250.0, 250.0, "{:+.0f} ms"),
    "none": ("Nothing", "This knob does nothing", None, 0.0, 1.0, ""),
}
LIVE_DEFAULTS = {"hue": 0.0, "wash": 0.0, "strobe_rate": 9.0}
DEFAULT_PADS = ["blinder", "strobe", "blackout", "jets", "fireworks", "mirror", "shockwave", "riser",
                "look:Moving Heads", "look:Lasers", "look:Beam Fan", "look:Spotlights",
                "look:Stage Wash", "look:Kaleidoscope", "look:Pyro", "look:Truss Chase"]
DEFAULT_KNOBS = ["brightness", "saturation", "speed", "smoothness", "hue", "wash", "strobe_rate", "timing"]
N_PADS, N_KNOBS, N_KEYS = 16, 8, 37


def job_name(job: str) -> str:
    if job.startswith("look:"):
        return job[5:]
    return (HITS.get(job) or KNOBS.get(job) or ("?",))[0]


def job_text(job: str) -> str:
    if job.startswith("look:"):
        cls = EFFECTS.get(job[5:])
        return (f"Switches to this look on the next bar line; the song takes over again at its next part. "
                f"{cls.description if cls else ''}").strip()
    return (HITS.get(job) or KNOBS.get(job) or ("", ""))[1]


# the notes the MPK mini Plus's pads send, pad 1..8 of bank A and of bank B, as read from a
# real one (Akai's drum layout, not a run of notes)
PAD_NOTES = [37, 36, 42, 54, 40, 38, 46, 44, 48, 47, 45, 43, 49, 55, 51, 53]
_OLD_GUESSES = ([36 + i for i in range(16)], [37, 36, 42, 82, 40, 38, 46, 44, 49, 55, 51, 53, 48, 47, 45, 43])


def default_map() -> dict:
    """The MPK mini Plus as it comes (read from a real one): pads on channel 10 with Akai's
    drum notes, knobs on CC 70-77 on channel 2, sending positions 0..127. Transport buttons are
    taken as MMC. "Set up controller" corrects what differs."""
    return {"pads": [{"src": f"n9:{PAD_NOTES[i]}", "job": j} for i, j in enumerate(DEFAULT_PADS)],
            "knobs": [{"src": f"c1:{70 + i}", "job": j} for i, j in enumerate(DEFAULT_KNOBS)],
            "rec": ["mmc:6"], "stop": ["mmc:1", "rt:252"], "play": ["mmc:2", "rt:250"]}


def clean_map(m) -> dict:
    """A stored map made whole: missing or broken parts come from the default."""
    d = default_map()
    if not isinstance(m, dict):
        return d
    for part, n, jobs in (("pads", N_PADS, None), ("knobs", N_KNOBS, KNOBS)):
        got = m.get(part)
        if isinstance(got, list) and len(got) == n:
            for i, c in enumerate(got):
                if isinstance(c, dict) and isinstance(c.get("src"), str) and isinstance(c.get("job"), str):
                    j = c["job"]
                    ok = (j in jobs) if jobs else (j in HITS or (j.startswith("look:") and j[5:] in EFFECTS))
                    d[part][i] = {"src": c["src"], "job": j if ok else d[part][i]["job"]}
    for k in ("rec", "stop", "play"):
        if isinstance(m.get(k), list) and all(isinstance(x, str) for x in m[k]):
            d[k] = list(m[k])
    # pads are effects only now: the first versions' next / hold look on pads 7 and 8 make way
    for i, old in ((6, "next"), (7, "hold")):
        if d["pads"][i]["job"] == old:
            d["pads"][i]["job"] = DEFAULT_PADS[i]
    # the first versions guessed the knobs on channel 1: they are on channel 2
    if [c["src"] for c in d["knobs"]] == [f"c0:{70 + i}" for i in range(N_KNOBS)]:
        for i, c in enumerate(d["knobs"]):
            c["src"] = f"c1:{70 + i}"
    # a map saved with one of the first versions' guessed pad notes gets the real layout
    if [c["src"] for c in d["pads"]] in [[f"n9:{n}" for n in g] for g in _OLD_GUESSES]:
        for i, c in enumerate(d["pads"]):
            c["src"] = f"n9:{PAD_NOTES[i]}"
    return d


# ------------------------------------------------------------------ MIDI in (winmm)
_MIM_DATA, _MIM_LONGDATA = 0x3C3, 0x3C4


class _MIDIHDR(ctypes.Structure):
    _fields_ = [("lpData", ctypes.c_void_p), ("dwBufferLength", ctypes.c_uint32),
                ("dwBytesRecorded", ctypes.c_uint32), ("dwUser", ctypes.c_size_t), ("dwFlags", ctypes.c_uint32),
                ("lpNext", ctypes.c_void_p), ("reserved", ctypes.c_size_t), ("dwOffset", ctypes.c_uint32),
                ("dwReserved", ctypes.c_size_t * 8)]


class _CAPS(ctypes.Structure):
    _fields_ = [("wMid", ctypes.c_uint16), ("wPid", ctypes.c_uint16), ("vDriverVersion", ctypes.c_uint32),
                ("szPname", ctypes.c_wchar * 32), ("dwSupport", ctypes.c_uint32)]


def _winmm():
    if os.name != "nt":
        return None
    try:
        w = ctypes.WinDLL("winmm")
    except OSError:
        return None
    H, U, P = ctypes.c_void_p, ctypes.c_uint, ctypes.POINTER
    w.midiInGetNumDevs.restype = U
    w.midiInGetDevCapsW.argtypes = [ctypes.c_size_t, P(_CAPS), U]
    w.midiInOpen.argtypes = [P(H), U, ctypes.c_void_p, ctypes.c_size_t, ctypes.c_uint32]
    for fn in ("midiInStart", "midiInStop", "midiInReset", "midiInClose"):
        getattr(w, fn).argtypes = [H]
    for fn in ("midiInPrepareHeader", "midiInAddBuffer", "midiInUnprepareHeader"):
        getattr(w, fn).argtypes = [H, P(_MIDIHDR), U]
    return w


_PROC = ctypes.WINFUNCTYPE(None, ctypes.c_void_p, ctypes.c_uint, ctypes.c_size_t, ctypes.c_size_t,
                           ctypes.c_size_t) if os.name == "nt" else None


def parse(raw) -> tuple | None:
    """A short MIDI message (the packed number winmm hands out) or a sysex (bytes) as
    ("note", ch, note, velocity 0..1) | ("cc", ch, number, 0..127) | ("pb", ch, -1..1) |
    ("mmc", command) | ("rt", status)."""
    if isinstance(raw, (bytes, bytearray)):
        if len(raw) >= 6 and raw[0] == 0xF0 and raw[1] == 0x7F and raw[3] == 0x06:
            return ("mmc", int(raw[4]))
        return None
    st, d1, d2 = raw & 0xFF, (raw >> 8) & 0x7F, (raw >> 16) & 0x7F
    if st >= 0xF8:
        return ("rt", st) if st in (0xFA, 0xFB, 0xFC) else None
    kind, ch = st & 0xF0, st & 0x0F
    if kind == 0x90:
        return ("note", ch, d1, d2 / 127.0)
    if kind == 0x80:
        return ("note", ch, d1, 0.0)
    if kind == 0xB0:
        return ("cc", ch, d1, d2)
    if kind == 0xE0:
        return ("pb", ch, ((d2 << 7 | d1) - 8192) / 8192.0)
    return None


def source(msg: tuple) -> str:
    """The control a message comes from, as text: 'n9:36' (a note), 'c0:70' (a CC), 'mmc:6'."""
    k = msg[0]
    if k == "note":
        return f"n{msg[1]}:{msg[2]}"
    if k == "cc":
        return f"c{msg[1]}:{msg[2]}"
    if k == "pb":
        return f"p{msg[1]}"
    return f"{k}:{msg[1]}"


class MidiInput(threading.Thread):
    """Every MIDI input of the PC, opened and kept open (a controller plugged in later is
    found within two seconds). Messages wait in `queue` for the engine thread."""

    def __init__(self):
        super().__init__(daemon=True)
        self.queue: deque = deque(maxlen=4096)
        self.names: list[str] = []
        self.running = True
        self._w = _winmm()
        self._open: list = []            # (handle, [headers], [buffers])
        self._long: deque = deque()
        self._closing = False
        self._proc = _PROC(self._callback) if _PROC else None

    def _callback(self, handle, msg, inst, p1, p2):     # winmm's own thread: only take note
        if msg == _MIM_DATA:
            self.queue.append((int(p1) & 0xFFFFFF, time.perf_counter()))    # with the moment it was played
        elif msg == _MIM_LONGDATA and not self._closing:
            self._long.append((int(inst), int(p1)))

    def _list(self) -> list[str]:
        out = []
        for i in range(self._w.midiInGetNumDevs()):
            c = _CAPS()
            if self._w.midiInGetDevCapsW(i, ctypes.byref(c), ctypes.sizeof(c)) == 0:
                out.append(c.szPname)
        return out

    def _close_all(self):
        self._closing = True
        for h, hdrs, _ in self._open:
            self._w.midiInReset(h)
            for hdr in hdrs:
                self._w.midiInUnprepareHeader(h, ctypes.byref(hdr), ctypes.sizeof(hdr))
            self._w.midiInClose(h)
        self._open = []
        self._long.clear()
        self._closing = False

    def _open_all(self, names: list[str]):
        self._close_all()
        opened = []
        for i, name in enumerate(names):
            h = ctypes.c_void_p()
            if self._w.midiInOpen(ctypes.byref(h), i, ctypes.cast(self._proc, ctypes.c_void_p), len(self._open),
                                  0x30000) != 0:
                continue                       # in use by a program that wants it alone
            hdrs, bufs = [], []
            for _ in range(2):                 # room for system-exclusive messages (transport buttons)
                buf = ctypes.create_string_buffer(256)
                hdr = _MIDIHDR(lpData=ctypes.addressof(buf), dwBufferLength=256)
                if self._w.midiInPrepareHeader(h, ctypes.byref(hdr), ctypes.sizeof(hdr)) == 0:
                    self._w.midiInAddBuffer(h, ctypes.byref(hdr), ctypes.sizeof(hdr))
                    hdrs.append(hdr)
                    bufs.append(buf)
            self._w.midiInStart(h)
            self._open.append((h, hdrs, bufs))
            opened.append(name)
        self.names = opened

    def run(self):
        if self._w is None:
            return
        seen, check = None, 0.0
        while self.running:
            now = time.monotonic()
            if now >= check:
                check = now + 2.0
                try:
                    names = self._list()
                    if names != seen:
                        seen = names
                        self._open_all(names)
                except Exception:
                    pass
            while self._long:
                idx, addr = self._long.popleft()
                try:
                    hdr = _MIDIHDR.from_address(addr)
                    if hdr.dwBytesRecorded:
                        self.queue.append(ctypes.string_at(hdr.lpData, hdr.dwBytesRecorded))
                    if idx < len(self._open):
                        self._w.midiInAddBuffer(self._open[idx][0], ctypes.byref(hdr), ctypes.sizeof(hdr))
                except Exception:
                    pass
            time.sleep(0.03)
        try:
            self._close_all()
        except Exception:
            pass


# ------------------------------------------------------------------ recorded hits
class PerformanceStore:
    """The hits played along with a song: {song key: [[seconds into the song, job, velocity,
    seconds held], ...]} in time order."""

    def __init__(self, path: str = PERF_FILE):
        self.path = path
        self.lock = threading.Lock()
        try:
            with open(path, encoding="utf-8") as fh:
                self.data = {k: [e for e in v if len(e) == 4] for k, v in json.load(fh).items()}
        except Exception:
            self.data = {}

    def get(self, key: str) -> list:
        return self.data.get(key, [])

    def add(self, key: str, ev: list):
        with self.lock:
            evs = self.data.setdefault(key, [])
            evs.insert(bisect.bisect([e[0] for e in evs], ev[0]), ev)
        self.save()

    def clear(self, key: str):
        with self.lock:
            self.data.pop(key, None)
        self.save()

    def save(self):
        with self.lock:
            text = json.dumps(self.data)
        threading.Thread(target=self._write, args=(text,), daemon=True).start()

    def _write(self, text: str):
        with self.lock:
            try:
                os.makedirs(os.path.dirname(self.path), exist_ok=True)
                with open(self.path + ".tmp", "w", encoding="utf-8") as fh:
                    fh.write(text)
                os.replace(self.path + ".tmp", self.path)
            except Exception:
                pass


# ------------------------------------------------------------------ the controller
def rotate_hue(x: np.ndarray, turns: float) -> np.ndarray:
    """Turn every colour around the colour wheel (white and grey stay what they are)."""
    a = 2 * math.pi * turns
    c, s = math.cos(a), math.sin(a) / math.sqrt(3)
    k = (1 - c) / 3
    m = np.array([[c + k, k - s, k + s], [k + s, c + k, k - s], [k - s, k + s, c + k]], np.float32)
    return np.clip(x @ m.T, 0, 1)


def _screen(base: np.ndarray, add: np.ndarray) -> np.ndarray:
    return base + (1.0 - base) * np.clip(add, 0, 1)


class Controller:

    def __init__(self, engine, store: PerformanceStore | None = None):
        self.e = engine
        self.s = engine.s
        self.input: MidiInput | None = None
        self.store = store or PerformanceStore()
        self.map = clean_map(self.s.get("midi_map"))
        self._index()
        self.live = dict(LIVE_DEFAULTS)
        # what the UI shows
        self.pad_lv = np.zeros(N_PADS, np.float32)      # how bright each pad glows right now
        self.pad_down = [False] * N_PADS
        self.knob_rel = [False] * N_KNOBS               # the knob sends steps, not positions
        self._knob_last = [None] * N_KNOBS
        self.knob_touch = np.zeros(N_KNOBS, np.float32)
        self.keys: dict[int, list] = {}                 # note -> [velocity, held, level, age]
        self.key_lo = 48                                # the note of the leftmost key
        self.pitch = self.mod = 0.0
        self.sustain = False
        self.bank = 0                                   # the pad bank touched last
        self.touched = ("", -1, 0.0)                    # (kind, index, when): the control moved last
        self.last_src = ""                              # what it sent, in words (shown on the page)
        self.solo: str | None = None                    # MIDI mode: the look a bank B pad switched on
        self.changed: set = set()                       # settings a knob changed (the UI moves its sliders)
        self.learn: list = []                           # set-up: the controls still to be pressed, in order
        self.map_dirty = False
        # the lights
        self.blind = self.blind_hold = 0.0
        self.strobe_lv, self.strobe_until, self._strobe_ph = 0.0, 0.0, 0.0
        self.black, self.black_until = False, 0.0
        self.fx: dict = {}                              # job -> the hit effect that is playing
        self._fx_inst: dict = {}
        self._spot, self._spot_pos = 0.0, 0.5
        self.last_light = 0.0
        # recording
        self.recording = False
        self.play = True
        self.song_key, self.song_t = "", None
        self._open: dict[int, list] = {}
        self._releases: list = []
        self._play_key, self._play_t = "", None
        self.now = 0.0
        self.msg_t: float | None = None                 # when the message being handled was played

    # ---------------------------------------------------------------- set-up
    def start(self):
        if self.input is None and self.s.get("midi", True):
            self.input = MidiInput()
            self.input.start()

    def stop(self):
        if self.input is not None:
            self.input.running = False
            self.input = None

    @property
    def devices(self) -> list[str]:
        return list(self.input.names) if self.input is not None else []

    def _index(self):
        self._by_src = {}
        for part in ("pads", "knobs"):
            for i, c in enumerate(self.map[part]):
                self._by_src[c["src"]] = (part, i)
        for k in ("rec", "stop", "play"):
            for src in self.map[k]:
                self._by_src[src] = (k, 0)

    def _store_map(self):
        self.s["midi_map"] = self.map
        self.map_dirty = True
        self._index()

    def set_job(self, part: str, i: int, job: str):
        self.map[part][i]["job"] = job
        self._store_map()

    def reset_map(self):
        self.map = default_map()
        self.knob_rel = [False] * N_KNOBS
        self._store_map()

    def begin_learn(self, controls: list):
        """controls: [("pads", 0), ("knobs", 3), ("rec", 0)...]: each takes the next pad, knob or
        button that is touched."""
        self.learn = list(controls)

    def _learn(self, msg) -> bool:
        part, i = self.learn[0]
        k = msg[0]
        if part == "pads" and not (k == "note" and msg[3] > 0):
            return k == "note"                      # a pad is a note; swallow its release
        if part == "knobs" and k != "cc":
            return False
        if part in ("rec", "stop", "play") and not (k in ("mmc", "rt") or (k == "cc" and msg[3] > 0)
                                                     or (k == "note" and msg[3] > 0)):
            return False
        src = source(msg)
        if part in ("pads", "knobs"):
            if any(c["src"] == src for c in self.map[part][:i]) and len(self.learn) > 1:
                return True                         # the same control again (a knob keeps sending)
            for other in self.map[part]:
                if other["src"] == src:
                    other["src"] = ""
            self.map[part][i]["src"] = src
            if part == "knobs":
                self.knob_rel[i], self._knob_last[i] = False, None
        else:
            self.map[part] = [src]
        self.learn.pop(0)
        self.touched = (part, i, self.now)
        self._store_map()
        return True

    # ---------------------------------------------------------------- messages
    def handle(self, msg: tuple):
        k = msg[0]
        if k == "note" and msg[3] > 0:
            self.last_src = f"note {msg[2]} on channel {msg[1] + 1}"
        elif k == "cc":
            self.last_src = f"CC {msg[2]} on channel {msg[1] + 1}"
        elif k in ("mmc", "rt"):
            self.last_src = f"transport message {msg[1]}"
        if self.learn and self._learn(msg):
            return
        hit = self._by_src.get(source(msg))
        if hit and hit[0] == "pads" and k == "note":
            self._pad(hit[1], msg[3])
        elif hit and hit[0] == "knobs" and k == "cc":
            self._knob(hit[1], msg[3])
        elif hit and hit[0] in ("rec", "stop", "play"):
            if k in ("mmc", "rt") or msg[3] > 0:
                self._transport(hit[0])
        elif k == "note":
            self._key(msg[2], msg[3])
        elif k == "pb":
            self.pitch = float(msg[2])
            self.touched = ("pitch", 0, self.now)
        elif k == "cc" and msg[2] == 1:
            self.mod = msg[3] / 127.0
            self.touched = ("mod", 0, self.now)
        elif k == "cc" and msg[2] == 64:
            self.sustain = msg[3] >= 64
            if not self.sustain:
                for key in self.keys.values():
                    key[1] = key[1] and key[4]

    def _transport(self, what: str):
        self.touched = (what, 0, self.now)
        if what == "rec":
            self.set_recording(not self.recording)
        elif what == "stop":
            self.set_recording(False)
        elif what == "play":
            self.play = not self.play

    def set_recording(self, on: bool):
        self.recording = bool(on)
        if not on:
            self._open.clear()

    def _key(self, note: int, vel: float):
        self.touched = ("keys", note, self.now)
        game = getattr(self.e, "game", None)
        if game is not None and game.takes_pads and game.mode == "keys":     # the pad game on the keys: C D E F G
            lane = KEY_LANES.get(note % 12)
            if lane is not None and vel > 0:
                game.press(lane, vel, self.msg_t)
            elif lane is not None:
                game.release(lane, self.msg_t)
            return
        if vel > 0:
            self.key_lo = min(self.key_lo, note)
            if note > self.key_lo + N_KEYS - 1:
                self.key_lo = note - (N_KEYS - 1)
            self.keys[note] = [vel, True, 0.0, 0.0, True]     # velocity, sounding, level, age, finger down
        elif note in self.keys:
            key = self.keys[note]
            key[4] = False
            key[1] = self.sustain

    def _knob(self, i: int, v: int):
        job = self.map["knobs"][i]["job"]
        self.touched = ("knobs", i, self.now)
        self.knob_touch[i] = 1.0
        if job not in KNOBS or job == "none":
            return
        _, _, key, lo, hi, _ = KNOBS[job]
        # an endless knob can send positions (0..127) or steps (1 = up, 127 = down): the same
        # small value twice in a row is a step, because a position never repeats while turning
        # (0 and 127 don't count: a position knob may repeat those at its end stops)
        if not self.knob_rel[i] and v == self._knob_last[i] and v in (1, 2, 3, 63, 65, 125, 126):
            self.knob_rel[i] = True
        self._knob_last[i] = v
        if self.knob_rel[i]:
            step = v if v < 64 else v - 128
            if v in (63, 65):
                step = v - 64
            x = self.knob_value(i) + step / 100.0
        else:
            x = v / 127.0
            if job in ("hue", "timing", "game_timing") and v in (63, 64):       # the middle is exactly zero
                x = 0.5
        val = lo + (hi - lo) * min(1.0, max(0.0, x))
        if key is None:
            self.live[job] = val
        else:
            self.s[key] = int(round(val)) if key == "sync_ms" else float(val)
            self.changed.add(key)
            self.e.apply_settings()

    def knob_value(self, i: int) -> float:
        """Where knob i stands, 0..1 of its range."""
        job = self.map["knobs"][i]["job"]
        if job not in KNOBS or job == "none":
            return 0.0
        _, _, key, lo, hi, _ = KNOBS[job]
        val = self.live.get(job, 0.0) if key is None else float(self.s.get(key, lo))
        return min(1.0, max(0.0, (val - lo) / (hi - lo)))

    def knob_text(self, i: int) -> str:
        job = self.map["knobs"][i]["job"]
        if job not in KNOBS or job == "none":
            return ""
        _, _, key, lo, hi, fmt = KNOBS[job]
        val = self.live.get(job, 0.0) if key is None else float(self.s.get(key, lo))
        return fmt.format(val * 360 if job == "hue" else val)

    def reset_live(self):
        self.live = dict(LIVE_DEFAULTS)

    def _pad(self, i: int, vel: float):
        self.touched = ("pads", i, self.now)
        self.bank = i // 8
        job = self.map["pads"][i]["job"]
        down = vel > 0
        if down == self.pad_down[i] and not down:
            return
        self.pad_down[i] = down
        if down:
            self.pad_lv[i] = max(0.35, vel)
        game = getattr(self.e, "game", None)
        if game is not None and game.takes_pads:                # the pad game is on
            b = i // 8
            if game.mode == "keys" or (b == 1 and game.mode not in ("duel", "band")):
                if down:                                        # a free pad: show time
                    game.fire(0)
                return
            # bank A plays it (two players: bank B is the second player)
            if down:
                game.press(i % 4, vel, self.msg_t, player=b)
            elif not self.pad_down[b * 8 + (i + 4) % 8]:        # (the lane's other pad may hold a long note)
                game.release(i % 4, self.msg_t, player=b)
            return
        self.fire(job, vel, down)
        recordable = job in RECORDED or job.startswith("look:")
        if down and self.recording and recordable and self.song_t is not None and self.song_key:
            self._open[i] = [self.song_t, job, round(vel, 2), self.song_key]
        elif not down and i in self._open:
            t0, job, vel, key = self._open.pop(i)
            if key == self.song_key and self.song_t is not None:
                self.store.add(key, [round(t0, 3), job, vel, round(min(30.0, max(0.05, self.song_t - t0)), 3)])

    def fire(self, job: str, vel: float, down: bool):
        """A pad goes down (or up): by hand, or played back from a recording."""
        d = self.e.director
        if job == "blinder":
            lv = 0.35 + 0.65 * vel
            self.blind_hold = lv if down else 0.0
            if down:
                self.blind = max(self.blind, lv)
        elif job == "strobe":
            if down:
                self.strobe_lv, self.strobe_until, self._strobe_ph = 0.4 + 0.6 * vel, self.now + 0.3, 0.0
            else:
                self.strobe_until = max(self.strobe_until, self.now)
                self.strobe_lv = -abs(self.strobe_lv)             # runs out its shortest burst, then stops
        elif job == "blackout":
            self.black = down
            if down:
                self.black_until = self.now + 0.12
        elif job in HIT_FX:
            if down:
                self.fx[job] = self.fx.get(job) or self._fx_inst.get(job) or HIT_FX[job](1)
                self.fx[job].press(vel)
            elif job in self.fx:
                self.fx[job].release()
        elif not down:
            return
        elif job.startswith("look:") and job[5:] in EFFECTS and self.s.get("source") == "midi":
            self.solo = None if self.solo == job[5:] else job[5:]      # MIDI mode: the pad is a switch
        elif job == "next":
            d.next_look()
        elif job == "hold":
            d.set_hold(not d.hold)
        elif job == "colours":
            d.new_colours()
        elif job == "record":
            self.set_recording(not self.recording)
        elif job.startswith("look:") and job[5:] in EFFECTS:
            d.pick_look(job[5:])

    # ---------------------------------------------------------------- every frame
    def tick(self, now: float, dt: float, song_key: str, song_t: float | None):
        """Take in what was played since the last frame and play back recorded hits.
        song_t: seconds into the song right now, when that is known."""
        self.now = now
        if song_key != self.song_key:
            self._open.clear()
        self.song_key, self.song_t = song_key, song_t
        if self.input is not None:
            q = self.input.queue
            while q:
                raw = q.popleft()
                raw, self.msg_t = raw if isinstance(raw, tuple) else (raw, None)
                msg = parse(raw)
                if msg:
                    try:
                        self.handle(msg)
                    except Exception:
                        pass
        # recorded hits come back at their place in the song
        for r in [r for r in self._releases if r[0] <= now]:
            self._releases.remove(r)
            self.fire(r[1], 0.0, False)
        prev = self._play_t if self._play_key == song_key else None
        self._play_key, self._play_t = song_key, song_t
        if self.play and song_key and song_t is not None and prev is not None and 0 < song_t - prev < 1.0:
            evs = self.store.get(song_key)
            if evs:
                ts = [e[0] for e in evs]
                for t, job, vel, dur in evs[bisect.bisect_right(ts, prev):bisect.bisect_right(ts, song_t)]:
                    if any(o[0] == t and o[1] == job for o in self._open.values()):
                        continue
                    self.fire(job, vel, True)
                    self._releases.append((now + dur, job))
        self.pad_lv *= math.exp(-dt / 0.25)
        for i, dn in enumerate(self.pad_down):
            if dn:
                self.pad_lv[i] = max(self.pad_lv[i], 0.6)
        self.knob_touch *= math.exp(-dt / 0.6)

    @property
    def active(self) -> bool:
        """The controller made light a moment ago (so the strip isn't handed back to WLED)."""
        return self.now - self.last_light < 3.0

    def render(self, img: np.ndarray, top: np.ndarray | None, f, dt: float, pal, strobe_ok: bool = True,
               solo: bool = False):
        """The show's frame (and the truss frame, if there is one) with everything the
        controller adds. solo: MIDI mode, where a bank B pad switches its look on and off
        (it still moves with the music, if any plays). Returns (img, top)."""
        now, n = self.now, len(img)
        img = np.asarray(img, np.float32)
        lit = False
        hue, wash = self.live["hue"], self.live["wash"]
        if abs(hue) > 0.004:
            img = rotate_hue(img, hue)
            top = rotate_hue(top, hue) if top is not None else None
        if wash > 0.01:
            add = pal.roles[1][None, :] * (0.6 * wash)
            img = _screen(img, add)
            top = _screen(top, add * 0.6) if top is not None else None
        u = (np.arange(n, dtype=np.float32) + 0.5) / n
        over = np.zeros((n, 3), np.float32)
        if solo and self.solo in EFFECTS:
            inst = self._fx_inst.get("solo")
            if inst is None or inst.n != n or inst.name != self.solo:
                inst = self._fx_inst["solo"] = EFFECTS[self.solo](n)
            self._solo_shift = (getattr(self, "_solo_shift", 0.0) + dt * 0.003) % 1.0
            over = np.clip(np.asarray(inst.render(f, dt, pal, {"shift": self._solo_shift, "speed": 1.0}),
                                      np.float32), 0, 1)
            lit = True
        # the light piano: a key is a place on the strip, its colour the note
        for note in list(self.keys):
            key = self.keys[note]
            vel, sounding = key[0], key[1]
            key[3] += dt
            if sounding:
                target = vel * (0.6 + 0.4 * math.exp(-key[3] / 1.2))      # struck, then settling
                key[2] = max(key[2], target) if key[3] < 0.05 else key[2] + (target - key[2]) * min(1, dt * 8)
            else:
                key[2] *= math.exp(-dt / 0.3)
                if key[2] < 0.01:
                    del self.keys[note]
                    continue
            pos = (note - self.key_lo + 0.5) / N_KEYS
            col = CHROMA_COLORS[note % 12] * (1 - 0.5 * math.exp(-key[3] / 0.06)) + 0.5 * math.exp(-key[3] / 0.06)
            shape = gauss(u, pos, max(1.3 / n, 0.55 / N_KEYS))
            over = np.maximum(over, col[None, :] * (shape * (0.25 + 0.75 * key[2]))[:, None])
            lit = True
        # the follow spot: the mod wheel opens it, the pitch wheel (or joystick) moves it
        want = max(self.mod, 0.6 if abs(self.pitch) > 0.04 else 0.0)
        self._spot += (want - self._spot) * min(1.0, dt * (12 if want > self._spot else 3))
        if self._spot > 0.01:
            self._spot_pos += (0.5 + 0.47 * self.pitch - self._spot_pos) * min(1.0, dt * 18)
            shape = gauss(u, self._spot_pos, 0.035 + 0.16 * self.mod)
            over = np.maximum(over, WARM_WHITE[None, :] * (shape * min(1.0, 0.35 + self._spot))[:, None])
            lit = True
        # the played effects (jets, fireworks, shockwave, riser...): each draws its own light
        for job in list(self.fx):
            inst = self.fx[job]
            if inst.n != n:                         # the strip's length is known only here
                fresh = HIT_FX[job](n)
                fresh.press(inst.vel)
                if not inst.held:
                    fresh.release()
                inst = self.fx[job] = fresh
            self._fx_inst[job] = inst
            out = inst.render(dt, pal)
            if out is None:
                del self.fx[job]
                continue
            over = np.maximum(over, np.clip(out, 0, 1))
            lit = True
        img = _screen(img, over)
        if top is not None:
            top = _screen(top, over)
        # blinder: warm white from the truss, the floor gets the spill
        self.blind = max(self.blind * math.exp(-dt / 0.45), self.blind_hold)
        if self.blind > 0.01:
            warm = WARM_WHITE[None, :] * (0.85 * self.blind ** 1.4)
            if top is not None:
                top, img = top + warm, img + warm * 0.45
            else:
                img = img + warm
            lit = True
        # strobe: hard flashes, dark in between
        if self.strobe_lv < 0 and now >= self.strobe_until:
            self.strobe_lv = 0.0
        if self.strobe_lv != 0.0 and strobe_ok:
            self._strobe_ph += dt * self.live["strobe_rate"]
            if self._strobe_ph % 1.0 < 0.4:
                flash = abs(self.strobe_lv)
                img = np.maximum(img, flash)
                top = np.maximum(top, flash) if top is not None else None
            else:
                img = img * 0.12
                top = top * 0.12 if top is not None else None
            lit = True
        if self.black or now < self.black_until:
            img = img * 0.0
            top = top * 0.0 if top is not None else None
        if lit:
            self.last_light = now
        return np.clip(img, 0, 1), (np.clip(top, 0, 1) if top is not None else None)
