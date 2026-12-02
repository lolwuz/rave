"""Audio capture: WASAPI loopback (what this PC is playing) and microphones.

Uses PyAudioWPatch, a PyAudio fork that exposes WASAPI loopback devices.
Captured audio is downmixed to mono float32 and kept in a ring buffer that
the analysis engine reads from.
"""
from __future__ import annotations

import threading
from dataclasses import dataclass

import numpy as np

try:
    import pyaudiowpatch as pyaudio
except ImportError:  # pragma: no cover
    pyaudio = None


@dataclass
class AudioDevice:
    index: int
    name: str
    kind: str          # "loopback" or "input"
    rate: int
    channels: int
    is_default: bool = False

    @property
    def label(self) -> str:
        base = self.name.replace(" [Loopback]", "")
        return base + ("  (default)" if self.is_default else "")


class RingBuffer:
    """Thread-safe mono ring buffer with a running write counter."""

    def __init__(self, size: int):
        self.size = size
        self.buf = np.zeros(size, np.float32)
        self.written = 0  # total samples ever written
        self.lock = threading.Lock()

    def write(self, x: np.ndarray):
        n = len(x)
        if n == 0:
            return
        with self.lock:
            if n >= self.size:
                self.buf[:] = x[-self.size:]
            else:
                pos = self.written % self.size
                end = pos + n
                if end <= self.size:
                    self.buf[pos:end] = x
                else:
                    k = self.size - pos
                    self.buf[pos:] = x[:k]
                    self.buf[: n - k] = x[k:]
            self.written += n

    def read_since(self, counter: int, max_n: int | None = None):
        """Return (samples written after `counter`, new counter)."""
        with self.lock:
            n = self.written - counter
            if max_n is not None:
                n = min(n, max_n)
            n = min(n, self.size)
            if n <= 0:
                return np.zeros(0, np.float32), self.written
            start = (self.written - n) % self.size
            if start + n <= self.size:
                out = self.buf[start:start + n].copy()
            else:
                k = self.size - start
                out = np.concatenate([self.buf[start:], self.buf[: n - k]])
            return out, self.written

    def latest(self, n: int) -> np.ndarray:
        with self.lock:
            n = min(n, self.size, self.written)
            if n <= 0:
                return np.zeros(0, np.float32)
            start = (self.written - n) % self.size
            if start + n <= self.size:
                return self.buf[start:start + n].copy()
            k = self.size - start
            return np.concatenate([self.buf[start:], self.buf[: n - k]])


class AudioCapture:
    def __init__(self, seconds: float = 32.0):      # MAEST looks at 30 s
        if pyaudio is None:
            raise RuntimeError("PyAudioWPatch is not installed: pip install pyaudiowpatch")
        self.pa = pyaudio.PyAudio()
        self.stream = None
        self.device: AudioDevice | None = None
        self.rate = 48000
        self.ring = RingBuffer(int(self.rate * seconds))
        self._seconds = seconds
        self.error: str | None = None
        self.pan = 0.0             # stereo balance of the last ~60 ms: -1 left .. 1 right

    # ------------------------------------------------------------------ devices
    def list_devices(self) -> list[AudioDevice]:
        # Re-create PyAudio so newly plugged-in devices show up.
        if self.stream is None:
            try:
                self.pa.terminate()
            except Exception:
                pass
            self.pa = pyaudio.PyAudio()
        devices: list[AudioDevice] = []
        try:
            wasapi = self.pa.get_host_api_info_by_type(pyaudio.paWASAPI)
        except OSError:
            return devices
        default_out = default_in = None
        try:
            default_out = self.pa.get_device_info_by_index(wasapi["defaultOutputDevice"])["name"]
        except Exception:
            pass
        try:
            default_in = self.pa.get_device_info_by_index(wasapi["defaultInputDevice"])["name"]
        except Exception:
            pass

        for d in self.pa.get_loopback_device_info_generator():
            base = d["name"].replace(" [Loopback]", "")
            devices.append(AudioDevice(d["index"], d["name"], "loopback",
                                       int(d["defaultSampleRate"]), int(d["maxInputChannels"]),
                                       is_default=(base == default_out)))
        for i in range(self.pa.get_device_count()):
            d = self.pa.get_device_info_by_index(i)
            if d["hostApi"] != wasapi["index"] or d["maxInputChannels"] <= 0:
                continue
            if d.get("isLoopbackDevice"):
                continue
            devices.append(AudioDevice(i, d["name"], "input", int(d["defaultSampleRate"]),
                                       int(d["maxInputChannels"]), is_default=(d["name"] == default_in)))
        # Default speaker loopback first, then other loopbacks, then mics.
        devices.sort(key=lambda d: (d.kind != "loopback", not d.is_default, d.name.lower()))
        return devices

    def default_device(self, devices: list[AudioDevice]) -> AudioDevice | None:
        for d in devices:
            if d.kind == "loopback" and d.is_default:
                return d
        return devices[0] if devices else None

    # ------------------------------------------------------------------ stream
    def start(self, device: AudioDevice):
        self.stop()
        self.error = None
        self.device = device
        self.rate = device.rate
        self.ring = RingBuffer(int(self.rate * self._seconds))
        channels = max(1, device.channels)
        self.pan = 0.0
        energy = [1e-9, 1e-9]      # smoothed left / right power

        def callback(data, frames, time_info, status):
            x = np.frombuffer(data, np.float32)
            if channels > 1:
                x = x.reshape(-1, channels)
                if len(x):
                    k = min(1.0, len(x) / (0.06 * self.rate))
                    energy[0] += (float(np.mean(x[:, 0] ** 2)) - energy[0]) * k
                    energy[1] += (float(np.mean(x[:, 1] ** 2)) - energy[1]) * k
                    tot = energy[0] + energy[1]
                    self.pan = (energy[1] - energy[0]) / tot if tot > 1e-8 else 0.0
                x = x.mean(axis=1)
            self.ring.write(x)
            return (None, pyaudio.paContinue)

        try:
            self.stream = self.pa.open(format=pyaudio.paFloat32, channels=channels, rate=self.rate,
                                       input=True, input_device_index=device.index,
                                       frames_per_buffer=max(128, self.rate // 200),
                                       stream_callback=callback)
            self.stream.start_stream()
        except Exception as e:  # device busy, unplugged, unsupported format...
            self.stream = None
            self.error = str(e)
            raise

    def stop(self):
        if self.stream is not None:
            try:
                self.stream.stop_stream()
                self.stream.close()
            except Exception:
                pass
            self.stream = None

    def close(self):
        self.stop()
        try:
            self.pa.terminate()
        except Exception:
            pass
