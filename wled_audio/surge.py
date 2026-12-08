"""Surge XT plays the pad game's notes, when it is installed.

A worker process loads the Surge XT plugin (VST3, through the pedalboard package), gives it a
patch (.fxp) per sound and renders every note a song's chart needs before it is played. The
game plays those notes like its own (game_sound.GameSound): the sound device's delay stays the
same, and a note that isn't ready yet is the built-in sound. (A process of its own: loading and
rendering hold Python's lock for up to 13 ms at a time, enough to make RAVE's sound crackle,
and a crash in the plugin can't take RAVE with it.)

Messages: RAVE writes one JSON line per job to the worker's stdin; the worker answers on stdout
with a 4-byte length, a JSON header and, for a rendered sound, its samples (float32). RAVE
closing stdin ends the worker.

A .fxp file is a 60-byte header and then the patch as Surge XT keeps it as its plugin state;
the plugin host (JUCE) wants that state inside a small XML document, in JUCE's own base64.
"""
from __future__ import annotations

import json
import os
import struct
import subprocess
import sys
import threading

import numpy as np

DRUMS = ("kick", "snare", "hat", "tom")            # the drum hits, in game_sound's order (KICK, SNARE, HAT, OTHER)
SOUNDS = ("pluck", "keys", "lead", "bass") + DRUMS
NAMES = dict(pluck="Guitar", keys="Keys", lead="Synth", bass="Bass", kick="Kick", snare="Snare", hat="Hi-hat",
             tom="Other drum hits")
# the patches that come with Surge XT (relative to its data folder)
PATCHES = dict(
    pluck=r"patches_factory\Plucks\E-Guitar.fxp",
    keys=r"patches_factory\Keys\EP 1.fxp",
    lead=r"patches_factory\Leads\Classic Lead 1.fxp",
    bass=r"patches_factory\Basses\E-Bass.fxp",
    kick=r"patches_3rdparty\Cybersoda\Drums\Acoustic Kick.fxp",
    snare=r"patches_3rdparty\Cybersoda\Drums\Acoustic Snare.fxp",
    hat=r"patches_3rdparty\Cybersoda\Drums\Acoustic HiHat.fxp",
    tom=r"patches_3rdparty\Cybersoda\Drums\Acoustic Tom.fxp",
)
# every patch is made as loud as the built-in sound it stands in for, measured on this note
REF_NOTE = dict(pluck=60, keys=64, lead=69, bass=40)
TAP = 0.25              # a tap holds the key this long (letting go of the pad ends it sooner)
TAIL = 1.5              # seconds of ring after the key comes up, at most
MAX_NOTES = 250         # rendered notes kept (about 50 MB)

_TABLE = ".ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+"
_JUCE_XML = 0x21324356  # "VC2!": JUCE's binary XML


def _dirs() -> list[str]:
    out = []
    for env in ("CommonProgramW6432", "CommonProgramFiles", "CommonProgramFiles(x86)"):
        d = os.environ.get(env)
        if d and os.path.join(d, "VST3") not in out:
            out.append(os.path.join(d, "VST3"))
    return out


def find_plugin() -> str | None:
    """Surge XT's VST3 (the file inside the bundle: the host can't scan the bundle folder)."""
    for d in _dirs():
        for sub in ("Surge Synth Team", ""):
            p = os.path.join(d, sub, "Surge XT.vst3", "Contents", "x86_64-win", "Surge XT.vst3")
            if os.path.isfile(p):
                return p
    return None


def data_dirs() -> list[str]:
    """Where Surge XT's patches are: next to the plugin, in its program folder, and the user's own."""
    cands = [os.path.join(d, "Surge Synth Team", "SurgeXTData") for d in _dirs()]
    cands += [os.path.join(os.environ.get("ProgramData", r"C:\ProgramData"), "Surge XT"),
              os.path.join(os.environ.get("ProgramFiles", r"C:\Program Files"), "Surge Synth Team", "Surge XT")]
    out = [d for d in cands if os.path.isdir(os.path.join(d, "patches_factory"))]
    user = os.path.join(os.path.expanduser("~"), "Documents", "Surge XT")
    if os.path.isdir(user):
        out.append(user)
    return out


def default_patch(name: str) -> str | None:
    for d in data_dirs():
        p = os.path.join(d, PATCHES[name])
        if os.path.isfile(p):
            return p
    return None


def patch_for(name: str, chosen: dict | None) -> str | None:
    """The patch a sound plays: the one chosen on the Game page, or Surge XT's own default."""
    p = (chosen or {}).get(name)
    return p if p and os.path.isfile(p) else default_patch(name)


def missing() -> str:
    """Why Surge XT can't play ("" when it can)."""
    if find_plugin() is None:
        return "Surge XT is not installed (surge-synthesizer.github.io)."
    try:
        import pedalboard  # noqa: F401
    except Exception:
        return "Needs the pedalboard package (pip install pedalboard)."
    return ""


def _b64(data: bytes) -> str:
    """JUCE's base64 (MemoryBlock::toBase64Encoding): the size, a dot, then 6 bits a character, lowest bits first."""
    bits = np.unpackbits(np.frombuffer(data, np.uint8), bitorder="little")
    n = (len(bits) + 5) // 6
    bits = np.concatenate([bits, np.zeros(n * 6 - len(bits), np.uint8)]).reshape(n, 6)
    vals = bits.astype(np.int64) @ (1 << np.arange(6))
    return f"{len(data)}." + "".join(_TABLE[v] for v in vals)


def state_for(fxp: str) -> bytes:
    """The plugin state that loads this patch."""
    with open(fxp, "rb") as fh:
        raw = fh.read()
    if raw[:4] != b"CcnK" or raw[8:12] != b"FPCh":
        raise ValueError("not a Surge patch")
    xml = ('<?xml version="1.0" encoding="UTF-8"?>\n<VST3PluginState><IComponent>' + _b64(raw[60:])
           + "</IComponent></VST3PluginState>").encode("utf-8")
    return struct.pack("<II", _JUCE_XML, len(xml)) + xml + b"\0"


def _loud(x: np.ndarray, rate: int) -> float:
    """How loud a hit sounds: its power over the first 0.2 s."""
    seg = x[:int(rate * 0.2)].astype(np.float64)
    return float(np.sqrt(np.mean(seg ** 2))) if len(seg) else 0.0


class _Renderer:
    """Surge XT itself, in the worker process: renders one sound at a time."""

    def __init__(self, rate: int):
        import pedalboard
        self.rate = int(rate)
        self.plugin = pedalboard.load_plugin(find_plugin())
        self.patches: dict = {}
        self.loaded = None
        self.gain: dict = {}

    def set_patch(self, name: str, path: str | None):
        self.patches[name] = path if path and os.path.isfile(path) else default_patch(name)
        self.gain.pop(name, None)
        if self.loaded == name:
            self.loaded = None

    def _load(self, name: str):
        if self.loaded == name:
            return
        path = self.patches.get(name)
        if not path:
            raise FileNotFoundError(name)
        self.plugin.raw_state = state_for(path)
        # the patch comes in during the first block the plugin plays: one silent block first
        self.plugin([], duration=0.05, sample_rate=self.rate, num_channels=2, reset=True)
        self.loaded = name
        if name not in self.gain:
            from .game_sound import render, render_drum
            ref = self._raw(REF_NOTE.get(name, 60), 0.0)
            own = (render_drum(DRUMS.index(name), self.rate) if name in DRUMS else
                   render(name, REF_NOTE[name], 0.0, self.rate))
            g = _loud(own, self.rate) / max(1e-4, _loud(ref, self.rate))
            self.gain[name] = float(min(g, 1.3 / max(1e-4, float(np.abs(ref).max())), 20.0))

    def _raw(self, midi: int, length: float) -> np.ndarray:
        hold = length if length > 0 else TAP
        a = self.plugin([(bytes([0x90, int(midi), 100]), 0.0), (bytes([0x80, int(midi), 0]), hold)],
                        duration=hold + TAIL, sample_rate=self.rate, num_channels=2, reset=True)
        x = np.asarray(a, np.float32).mean(axis=0)
        pk = float(np.abs(x).max())
        if pk <= 1e-5:
            return x[:int(self.rate * 0.05)]
        loud = np.flatnonzero(np.abs(x) > pk * 0.003)               # the ring, down to -50 dB
        end = min(len(x), int(loud[-1]) + int(self.rate * 0.03))
        x = x[:end].copy()
        fade = min(len(x), int(self.rate * 0.03))
        x[-fade:] *= np.linspace(1.0, 0.0, fade, dtype=np.float32)
        return x

    def render(self, name: str, midi: int, length: float) -> np.ndarray:
        self._load(name)
        return (self._raw(midi, length) * self.gain[name]).astype(np.float32)


def _child():
    """The worker process: jobs on stdin, sounds back on stdout, until stdin closes."""
    inp = os.fdopen(os.dup(0), "rb")
    out = os.fdopen(os.dup(1), "wb")
    os.dup2(os.open(os.devnull, os.O_RDONLY), 0)              # stray prints can't corrupt the messages
    os.dup2(os.open(os.devnull, os.O_WRONLY), 1)
    sys.stdin, sys.stdout = open(os.devnull), open(os.devnull, "w")

    def send(head: dict, data: bytes = b""):
        h = json.dumps(head).encode("utf-8")
        out.write(struct.pack("<II", len(h), len(data)) + h + data)
        out.flush()

    r = None
    for line in inp:
        try:
            job = json.loads(line)
        except Exception:
            continue
        op = job.get("op")
        try:
            if op == "init":
                r = _Renderer(job["rate"])
                for name in SOUNDS:
                    r.set_patch(name, (job.get("patches") or {}).get(name))
                for name in DRUMS:                  # the drums first: they are needed from the first hit
                    try:
                        send(dict(op="sound", key=[name, 60, 0.0], gen=0), r.render(name, 60, 0.0).tobytes())
                    except Exception:
                        pass
                send(dict(op="ready"))
            elif r is None:
                continue
            elif op == "patch":
                r.set_patch(job["name"], job.get("path"))
                if job["name"] in DRUMS:
                    send(dict(op="sound", key=[job["name"], 60, 0.0], gen=job["gen"]),
                         r.render(job["name"], 60, 0.0).tobytes())
            elif op == "note":
                name, midi, length = job["key"]
                send(dict(op="sound", key=[name, midi, length], gen=job["gen"]),
                     r.render(name, int(midi), float(length)).tobytes())
        except Exception as e:
            if op == "init":
                send(dict(op="error", msg=f"Surge XT didn't load: {e}"[:200]))
                return


_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_CHILD = "import sys; sys.path.insert(0, sys.argv[1]); from wled_audio.surge import _child; _child()"


class SurgeBank:
    """RAVE's side of the worker. Any thread may ask for notes; what is ready is there at once
    (note(), drums), the rest comes in the background."""

    def __init__(self, rate: int, chosen: dict | None = None):
        self.rate = int(rate)
        self.error = ""
        self.ready = False                # the plugin is loaded and the drums are rendered
        self.drums: list = [None] * len(DRUMS)
        self._cache: dict = {}
        self._asked: set = set()
        self._lock = threading.Lock()
        self._proc = None
        self._chosen = {n: patch_for(n, chosen) for n in SOUNDS}
        self._gen = dict.fromkeys(SOUNDS, 0)        # patch changes so far: a sound of an older patch is dropped
        threading.Thread(target=self._run, daemon=True, name="surge").start()

    # ------------------------------------------------------------------ asked from any thread
    @staticmethod
    def key(name: str, midi: int, length: float) -> tuple:
        return name, int(midi), round(max(0.0, length) * 4) / 4.0

    def note(self, name: str, midi: int, length: float):
        """The rendered note (mono float32), or None if it isn't ready (then it is asked for)."""
        k = self.key(name, midi, length)
        s = self._cache.get(k)
        if s is None:
            self.want([k])
        return s

    def want(self, notes):
        """Render these (sound, MIDI note, length) ahead of time."""
        lines = []
        with self._lock:
            for n in notes:
                k = self.key(*n)
                if k[0] in SOUNDS and k not in self._cache and k not in self._asked:
                    self._asked.add(k)
                    lines.append(dict(op="note", key=list(k), gen=self._gen[k[0]]))
        self._send(*lines)

    def set_patch(self, name: str, path: str | None):
        """Another patch for a sound (None: Surge XT's default)."""
        with self._lock:
            self._chosen[name] = path
            self._gen[name] += 1
            gen = self._gen[name]
            for k in [k for k in self._cache if k[0] == name]:
                del self._cache[k]
            self._asked = {k for k in self._asked if k[0] != name}
        self._send(dict(op="patch", name=name, path=path, gen=gen))

    def close(self):
        p, self._proc = self._proc, None
        if p is not None:
            try:
                p.stdin.close()                        # the worker ends itself
                p.wait(2.0)
            except Exception:
                try:
                    p.kill()
                except Exception:
                    pass

    # ------------------------------------------------------------------ the worker
    def _send(self, *jobs):
        p = self._proc
        if p is None or not jobs:
            return
        try:
            with self._lock:
                p.stdin.write(b"".join(json.dumps(j).encode("utf-8") + b"\n" for j in jobs))
                p.stdin.flush()
        except Exception:
            pass

    def _run(self):
        flags = 0
        if sys.platform == "win32":                    # no console window; leave the CPU to the show
            flags = subprocess.CREATE_NO_WINDOW | subprocess.BELOW_NORMAL_PRIORITY_CLASS
        # packaged RAVE.exe has no Python to run "-c" with: it starts itself in worker mode
        cmd = [sys.executable, "--surge-child"] if getattr(sys, "frozen", False) \
            else [sys.executable, "-c", _CHILD, _ROOT]
        try:
            p = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                                 creationflags=flags, cwd=_ROOT)
        except Exception as e:
            self.error = f"Surge XT didn't start: {e}"[:200]
            return
        self._proc = p
        with self._lock:
            asked = sorted(self._asked)
            self._asked.clear()
        self._send(dict(op="init", rate=self.rate, patches=self._chosen))
        self.want(asked)                                 # what was asked for before the worker ran
        src = p.stdout
        try:
            while True:
                hdr = src.read(8)
                if len(hdr) < 8:
                    break
                hl, dl = struct.unpack("<II", hdr)
                head = json.loads(src.read(hl))
                data = src.read(dl) if dl else b""
                op = head.get("op")
                if op == "ready":
                    self.ready = True
                elif op == "error":
                    self.error = head.get("msg", "Surge XT didn't load")
                elif op == "sound":
                    k = self.key(*head["key"])
                    x = np.frombuffer(data, np.float32)
                    if head.get("gen") != self._gen.get(k[0]):
                        continue                     # a sound of a patch since changed
                    if k[0] in DRUMS:
                        self.drums[DRUMS.index(k[0])] = x
                    else:
                        with self._lock:
                            if k in self._asked:
                                self._asked.discard(k)
                                if len(self._cache) >= MAX_NOTES:
                                    del self._cache[next(iter(self._cache))]
                                self._cache[k] = x
        except Exception:
            pass
        if not self.error and p is self._proc:
            self.error = "Surge XT stopped." if not self.ready else "Surge XT stopped; the built-in sounds play."
        self.ready = False
