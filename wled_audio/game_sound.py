"""The pad game's sound: what you play is heard, and the music answers to how you play.

GameSound    a small synth on the default output (WASAPI, about 20 ms; the default MME path
             is closer to 100). A hit plays its note on an instrument: keys, guitar, synth,
             bass or drums. A pad with no note under it is a dull dead note. With Surge XT
             installed, Surge XT's patches play the notes instead (surge.py); a note it hasn't
             rendered yet is the built-in sound.
PlayerVolume the music player's own volume in Windows' mixer (pycaw): it dips when notes are
             missed and comes back with the next hits. Only that program's sound changes.

RAVE listens to what the PC plays, so the lights hear all of this too, a little; a learned
song's show comes from what was learned, not from what is heard.
"""
from __future__ import annotations

import atexit
import json
import os
import threading
import time

import numpy as np

# what the Game page offers, in this order ("off" comes first there)
INSTRUMENTS = {"auto": "Auto", "keys": "Keys", "pluck": "Guitar", "lead": "Synth", "bass": "Bass",
               "drums": "Drums", "click": "Click"}
MELODIC = ("keys", "pluck", "lead", "bass")
KICK, SNARE, HAT, OTHER = range(4)
# Auto: the instrument that fits the song's style plays the tune, drums play the drum hits
BY_GENRE = dict(rock="pluck", metal="pluck", acoustic="pluck", latin="pluck", edm="lead", hiphop="bass",
                pop="keys", chill="keys", jazz="keys", classical="keys")
RANGES = dict(keys=(55, 84), pluck=(50, 79), lead=(57, 86), bass=(31, 50))     # MIDI notes an instrument sounds good in


def instrument_for(genre) -> str:
    return BY_GENRE.get(genre or "", "keys")


def fit(midi: float, inst: str) -> int:
    """The note, moved by octaves into the instrument's range."""
    lo, hi = RANGES.get(inst, (55, 84))
    m = int(round(midi))
    while m < lo:
        m += 12
    while m > hi:
        m -= 12
    return m


def render(inst: str, midi: int, length: float, rate: int) -> np.ndarray:
    """One note (mono, about -1..1). length: seconds the pad stays down for a long note, 0 = a tap."""
    f = 440.0 * 2.0 ** ((midi - 69) / 12.0)
    hold = max(0.0, length)
    if inst == "keys":                      # an electric piano: a soft bell on a round tone
        n = int(rate * (1.1 + hold))
        t = np.arange(n) / rate
        idx = 1.6 * np.exp(-t / 0.25) + 0.25
        x = np.sin(2 * np.pi * f * t + idx * np.sin(2 * np.pi * f * t)) * np.exp(-t / (0.55 + 0.6 * hold))
        x += 0.22 * np.sin(2 * np.pi * f * 4.0 * t) * np.exp(-t / 0.07)
        x *= 0.62
    elif inst == "pluck":                   # a plucked string: the overtones die first
        n = int(rate * (0.9 + hold))
        t = np.arange(n) / rate
        x = np.zeros(n)
        slow = 1.0 + 0.8 * hold
        for h in range(1, 11):
            if f * h > rate * 0.45:
                break
            x += np.sin(2 * np.pi * f * h * t + 0.3 * h) / h * np.exp(-t * (2.2 + 1.5 * h) / slow)
        x *= 0.6
    elif inst == "lead":                    # a synth lead: two saws a little apart, held as long as the pad
        n = int(rate * (0.32 + hold))
        t = np.arange(n) / rate
        x = np.zeros(n)
        bright = 0.35 + 0.65 * np.exp(-t / 0.18)
        for h in range(1, 13):
            if f * h > rate * 0.45:
                break
            g = (1.0 / h) * (bright ** (h - 1) if h > 1 else 1.0)
            x += g * (np.sin(2 * np.pi * f * h * t) + np.sin(2 * np.pi * f * 1.006 * h * t))
        env = np.minimum(1.0, t / 0.006) * np.where(t < 0.12 + hold, 1.0 - 0.25 * np.minimum(1.0, t / 0.12),
                                                    0.75 * np.exp(-(t - 0.12 - hold) / 0.06))
        x *= env * 0.26
    elif inst == "bass":                    # a round bass
        n = int(rate * (0.7 + hold))
        t = np.arange(n) / rate
        x = (np.sin(2 * np.pi * f * t + 0.8 * np.exp(-t / 0.08) * np.sin(2 * np.pi * f * t))
             + 0.35 * np.sin(2 * np.pi * 2 * f * t) * np.exp(-t / 0.12)
             + 0.18 * np.sin(2 * np.pi * 3 * f * t) * np.exp(-t / 0.08)) * np.exp(-t / (0.32 + 0.6 * hold))
        x *= 0.8
    else:
        raise ValueError(inst)
    x[:int(rate * 0.002)] *= np.linspace(0.0, 1.0, int(rate * 0.002))            # no click at the start
    tail = int(rate * 0.03)
    x[-tail:] *= np.linspace(1.0, 0.0, tail)
    return x.astype(np.float32)


def render_drum(kind: int, rate: int) -> np.ndarray:
    rng = np.random.default_rng(7 + kind)
    if kind == KICK:
        t = np.arange(int(rate * 0.28)) / rate
        ph = 2 * np.pi * (48.0 * t + (150.0 - 48.0) * 0.035 * (1.0 - np.exp(-t / 0.035)))
        x = np.sin(ph) * np.exp(-t / 0.085) + 0.25 * rng.normal(0, 1, len(t)) * np.exp(-t / 0.004)
        x *= 0.95
    elif kind == SNARE:
        t = np.arange(int(rate * 0.22)) / rate
        noise = rng.normal(0, 1, len(t))
        noise = noise - np.convolve(noise, np.ones(12) / 12, mode="same")         # the low end out of the noise
        x = 0.55 * noise * np.exp(-t / 0.055) + 0.5 * np.sin(2 * np.pi * 185 * t) * np.exp(-t / 0.04)
        x *= 0.6
    elif kind == HAT:
        t = np.arange(int(rate * 0.07)) / rate
        noise = rng.normal(0, 1, len(t))
        noise = noise - np.convolve(noise, np.ones(4) / 4, mode="same")
        x = noise * np.exp(-t / 0.014) * 0.4
    else:                                   # everything else: a tom
        t = np.arange(int(rate * 0.3)) / rate
        ph = 2 * np.pi * (95.0 * t + (170.0 - 95.0) * 0.05 * (1.0 - np.exp(-t / 0.05)))
        x = np.sin(ph) * np.exp(-t / 0.1) * 0.8
    x[-64:] *= np.linspace(1.0, 0.0, 64)
    return x.astype(np.float32)


def render_dead(rate: int) -> np.ndarray:
    """A pad with no note under it: a short dull thud."""
    t = np.arange(int(rate * 0.07)) / rate
    rng = np.random.default_rng(3)
    noise = np.convolve(rng.normal(0, 1, len(t)), np.ones(24) / 24, mode="same")
    x = (0.9 * noise + 0.5 * np.sin(2 * np.pi * 82 * t)) * np.exp(-t / 0.016) * 0.5
    return x.astype(np.float32)


def render_click(lane: int, rate: int) -> np.ndarray:
    t = np.arange(int(rate * 0.028)) / rate
    return (0.36 * np.exp(-t / 0.006) * np.sin(2 * np.pi * (900 + 200 * (lane % 5)) * t)).astype(np.float32)


class GameSound:
    """Plays what the pads play. Any thread may call it; the sound device asks for more
    through _fill() on its own thread."""

    def __init__(self, volume: float = 0.6, device: bool = True):
        self.rate = 48000
        self.volume = float(volume)
        self.latency = 0.0
        self._lock = threading.Lock()
        self._voices: list = []           # [samples, position, left, right, key, fading out from]
        self._cache: dict = {}
        self._pa = self._stream = None
        self.surge = None                 # surge.SurgeBank, when Surge XT plays the notes
        if device:
            self._open()
        self._dead = render_dead(self.rate)
        self._drums = [render_drum(k, self.rate) for k in range(4)]
        self._clicks = [render_click(i, self.rate) for i in range(5)]

    def _open(self):
        import pyaudiowpatch as pyaudio
        self._pa = pyaudio.PyAudio()
        kw = {}
        try:                               # WASAPI's default output: a fifth of the delay of the default (MME)
            dev = self._pa.get_device_info_by_index(self._pa.get_host_api_info_by_type(pyaudio.paWASAPI)["defaultOutputDevice"])
            self.rate = int(dev["defaultSampleRate"])
            kw = dict(output_device_index=dev["index"])
        except Exception:
            pass
        try:
            self._stream = self._pa.open(format=pyaudio.paFloat32, channels=2, rate=self.rate, output=True,
                                         frames_per_buffer=128, stream_callback=self._fill, **kw)
        except Exception:
            if not kw:
                raise
            self.rate = 48000
            self._stream = self._pa.open(format=pyaudio.paFloat32, channels=2, rate=self.rate, output=True,
                                         frames_per_buffer=128, stream_callback=self._fill)
        try:
            self.latency = float(self._stream.get_output_latency())
        except Exception:
            pass

    # ------------------------------------------------------------------ the device's side
    def mix(self, frames: int) -> np.ndarray:
        """The next frames of everything that sounds (frames x 2, float32)."""
        out = np.zeros((frames, 2), np.float32)
        fade = int(self.rate * 0.05)
        with self._lock:
            for v in self._voices:
                s, p = v[0], v[1]
                k = min(frames, len(s) - p)
                seg = s[p:p + k]
                if v[5] is not None:                           # let go: out in 50 ms
                    g = np.clip(1.0 - (np.arange(p, p + k) - v[5]) / fade, 0.0, 1.0)
                    seg = seg * g
                    if p + k - v[5] >= fade:
                        k_end = len(s)
                    else:
                        k_end = p + k
                else:
                    k_end = p + k
                out[:k, 0] += seg * v[2]
                out[:k, 1] += seg * v[3]
                v[1] = k_end
            self._voices = [v for v in self._voices if v[1] < len(v[0])]
        np.tanh(out, out=out)                                  # many notes at once stay soft
        return out

    def _fill(self, _in, frames, _time, _status):
        import pyaudiowpatch as pyaudio
        return (self.mix(frames).tobytes(), pyaudio.paContinue)

    # ------------------------------------------------------------------ playing
    def _add(self, samples: np.ndarray, gain: float, pan: float, key=None):
        g = self.volume * gain
        pan = max(-1.0, min(1.0, pan))
        with self._lock:
            if key is not None:
                for v in self._voices:
                    if v[4] == key and v[5] is None:
                        v[5] = v[1]
            if len(self._voices) >= 16:
                self._voices.pop(0)
            self._voices.append([samples, 0, g * min(1.0, 1.0 - 0.45 * pan), g * min(1.0, 1.0 + 0.45 * pan), key, None])

    def use_surge(self, on: bool, chosen: dict | None = None):
        """Surge XT plays the notes (on), or the built-in synth does. chosen: sound -> patch file."""
        if on and self.surge is None:
            from .surge import SurgeBank
            self.surge = SurgeBank(self.rate, chosen)
        elif not on and self.surge is not None:
            self.surge.close()
            self.surge = None

    def _note(self, inst: str, midi: int, length: float) -> np.ndarray:
        k = (inst, int(midi), round(max(0.0, length) * 4) / 4.0)
        sb = self.surge
        if sb is not None:
            s = sb.note(inst, k[1], k[2])
            if s is not None:
                return s
        s = self._cache.get(k)
        if s is None:
            s = render(inst, k[1], k[2], self.rate)
            if len(self._cache) > 400:
                self._cache.clear()
            self._cache[k] = s
        return s

    def prepare(self, notes):
        """Make these (instrument, MIDI note, length) ready ahead of time, in the background."""
        notes = set((i, int(m), round(max(0.0, ln) * 4) / 4.0) for i, m, ln in notes)
        if self.surge is not None:
            self.surge.want(notes)

        def work():
            for i, m, ln in notes:
                try:
                    self._note(i, m, ln)
                except Exception:
                    return
        threading.Thread(target=work, daemon=True).start()

    def note(self, inst: str, midi: float, length: float = 0.0, vel: float = 1.0, pan: float = 0.0, key=None,
             *, exact: bool = False, gain: float = 1.0):
        """key: who plays it (player, lane), so that letting go of the pad ends it."""
        pitch = int(round(midi)) if exact else fit(midi, inst)
        self._add(self._note(inst, pitch, length), gain * (0.5 + 0.5 * min(1.0, vel)), pan, key)

    def drum(self, kind: int, vel: float = 1.0, pan: float = 0.0):
        sb = self.surge
        s = sb.drums[kind % 4] if sb is not None else None
        self._add(s if s is not None else self._drums[kind % 4], 0.5 + 0.5 * min(1.0, vel), pan)

    def dead(self, pan: float = 0.0):
        self._add(self._dead, 0.8, pan)

    def click(self, lane: int = 0, pan: float = 0.0):
        self._add(self._clicks[lane % len(self._clicks)], 1.0, pan)

    def release(self, key):
        with self._lock:
            for v in self._voices:
                if v[4] == key and v[5] is None:
                    v[5] = v[1]

    def close(self):
        self.use_surge(False)
        try:
            if self._stream is not None:
                self._stream.stop_stream()
                self._stream.close()
            if self._pa is not None:
                self._pa.terminate()
        except Exception:
            pass


# ============================================================================= the player's volume
def _restore_file() -> str:
    return os.path.join(os.environ.get("APPDATA", os.path.expanduser("~")), "WLEDAudio", "player_volume.json")


class PlayerVolume:
    """Turns the music player down and back up in Windows' volume mixer (its own slider there,
    nothing else). set(app, level) from any thread; a thread of its own talks to Windows.
    The volumes it found are written down while it holds them lower, so that a crash can't leave
    the player quiet: the next start puts them back."""

    def __init__(self):
        self.ok = True                    # pycaw is there and the player was found
        self.found = ""
        self._app = ""
        self._want = 1.0
        self._stop = False
        self._wake = threading.Event()
        self._th: threading.Thread | None = None
        atexit.register(self.close)

    def set(self, app: str, level: float):
        """app: the player (as Windows names it: 'Spotify'); level: 1 = as it was, 0.3 = at 30 %."""
        self._app = (app or "").lower()
        self._want = max(0.05, min(1.0, float(level)))
        if (self._th is None or not self._th.is_alive()) and self._want < 0.999 and self.ok:
            self._stop = False
            self._th = threading.Thread(target=self._run, daemon=True, name="player-volume")
            self._th.start()

    def restore(self):
        self._want = 1.0

    def close(self):
        self._want = 1.0
        self._stop = True
        th = self._th
        if th is not None and th.is_alive() and th is not threading.current_thread():
            th.join(1.0)

    @staticmethod
    def _matches(proc: str, app: str) -> bool:
        p = proc.lower().replace(".exe", "")
        return bool(p) and bool(app) and (p in app or app in p)

    @staticmethod
    def recover():
        """A run that ended while the player was turned down: put its volume back."""
        path = _restore_file()
        try:
            saved = json.load(open(path, encoding="utf-8"))
        except Exception:
            return
        try:
            import comtypes
            from pycaw.pycaw import AudioUtilities
            comtypes.CoInitialize()
            for s in AudioUtilities.GetAllSessions():
                name = s.Process.name() if s.Process else ""
                if name in saved:
                    s.SimpleAudioVolume.SetMasterVolume(float(saved[name]), None)
        except Exception:
            pass
        try:
            os.remove(path)
        except OSError:
            pass

    def _run(self):
        try:
            import comtypes
            from pycaw.pycaw import AudioUtilities
            comtypes.CoInitialize()
        except Exception:
            self.ok = False
            self._th = None
            return
        held: dict = {}                   # process name -> (its volume control, the volume it had)
        app = ""
        level = 1.0
        last_look = 0.0
        path = _restore_file()
        idle = 0.0
        try:
            while True:
                want = 1.0 if self._stop else self._want
                now = time.perf_counter()
                if (self._app != app or (not held and now - last_look > 2.0)) and want < 0.999:
                    for _n, (vol, was) in held.items():      # another player: the old one gets its volume back
                        try:
                            vol.SetMasterVolume(was, None)
                        except Exception:
                            pass
                    held, app, last_look = {}, self._app, now
                    try:
                        for s in AudioUtilities.GetAllSessions():
                            name = s.Process.name() if s.Process else ""
                            if self._matches(name, app) and name not in held:
                                held[name] = (s.SimpleAudioVolume, float(s.SimpleAudioVolume.GetMasterVolume()))
                    except Exception:
                        held = {}
                    self.found = ", ".join(held)
                    if held:
                        try:
                            os.makedirs(os.path.dirname(path), exist_ok=True)
                            json.dump({n: was for n, (_v, was) in held.items()}, open(path, "w", encoding="utf-8"))
                        except Exception:
                            pass
                # down fast, up a little slower: a dip is felt at once and comes back without a jolt
                step = 0.02 / (0.04 if want < level else 0.16)
                new = max(want, level - step) if want < level else min(want, level + step)
                if abs(new - level) > 1e-4:
                    level = new
                    for _n, (vol, was) in held.items():
                        try:
                            vol.SetMasterVolume(max(0.0, min(1.0, was * level)), None)
                        except Exception:
                            pass
                    idle = 0.0
                else:
                    idle += 0.02
                if level >= 0.999 and self._want >= 0.999 and (self._stop or idle > 5.0):
                    break
                time.sleep(0.02)
        finally:
            for _n, (vol, was) in held.items():
                try:
                    vol.SetMasterVolume(was, None)
                except Exception:
                    pass
            try:
                os.remove(path)
            except OSError:
                pass
            self._th = None
