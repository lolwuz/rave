"""PC lighting: the RGB inside the PC (graphics card, motherboard, ARGB fans, RAM) joins the
show through OpenRGB's SDK server (https://openrgb.org, port 6742).

Modes (setting "pc_lights"):
  * "follow": every device plays along with the strip. Multi-LED zones (fans, RAM sticks,
    the GPU light bar) get the strip resampled onto their LEDs, single-LED zones get the
    show's dominant colour. Updated ~30x per second from a worker thread.
  * "off":    all PC lighting dark while RAVE runs (a cinema / stage-black PC).
  * "leave":  RAVE doesn't touch the PC lighting.
When RAVE stops streaming (title bar Off, or handing back to WLED in silence), the devices get
their own lighting mode back, like WLED does.

RAVE can start OpenRGB itself (hidden, server mode) when it isn't running. OpenRGB sees the
graphics card and motherboard as a normal user; RGB RAM needs OpenRGB running as administrator
with the PawnIO driver (see OpenRGB's docs). Fans on the motherboard's ARGB headers appear
once their LED count is set in OpenRGB (Zones -> Resize).
"""
from __future__ import annotations

import os
import socket
import subprocess
import threading
import time

import numpy as np

PORT = 6742
EXE_CANDIDATES = (r"C:\Program Files\OpenRGB\OpenRGB.exe", r"C:\Program Files (x86)\OpenRGB\OpenRGB.exe",
                  os.path.expandvars(r"%LOCALAPPDATA%\Programs\OpenRGB\OpenRGB.exe"))


def _port_open(host="127.0.0.1", port=PORT, timeout=0.3) -> bool:
    try:
        with socket.create_connection((host, port), timeout):
            return True
    except OSError:
        return False


def find_exe() -> str | None:
    return next((p for p in EXE_CANDIDATES if os.path.exists(p)), None)


def _resample(rgb: np.ndarray, n: int) -> np.ndarray:
    if n == len(rgb):
        return rgb
    src = (np.arange(len(rgb)) + 0.5) / len(rgb)
    dst = (np.arange(n) + 0.5) / n
    if n < len(rgb):                                  # average each LED's share of the strip
        edges = np.linspace(0, len(rgb), n + 1)
        out = np.empty((n, 3), np.float32)
        for i in range(n):
            a, b = int(edges[i]), max(int(edges[i]) + 1, int(np.ceil(edges[i + 1])))
            seg = rgb[a:b]
            w = seg.max(axis=1) + 1e-3                # brighter pixels count more (keeps hits punchy)
            out[i] = (seg * w[:, None]).sum(0) / w.sum()
        return out
    return np.stack([np.interp(dst, src, rgb[:, c]) for c in range(3)], axis=1)


def _dominant(rgb: np.ndarray) -> np.ndarray:
    """One colour for a single-LED zone: the colour of the brightest part of the strip, at the
    strip's overall level."""
    lum = rgb.max(axis=1)
    k = max(1, len(rgb) // 4)
    top = np.argsort(-lum)[:k]
    col = rgb[top].mean(0)
    level = float(np.sqrt(lum.mean() * lum.max())) if lum.max() > 0 else 0.0
    m = col.max()
    return col / m * level if m > 1e-4 else col


class PCLights(threading.Thread):
    def __init__(self, settings: dict):
        super().__init__(daemon=True)
        self.s = settings
        self.running = True
        self._frame = None
        self._active = False
        self._last_push = 0.0
        self._lock = threading.Lock()
        self.client = None
        self.devices = []                 # [(device, original mode index, zone plan)]
        self.status = "PC lighting: off"
        self.started_server = None        # Popen when RAVE started OpenRGB itself
        self._taken = False               # devices are in RAVE's (Direct) mode
        self._last_cols = {}
        self._next_try = 0.0

    # ---- called by the engine every frame
    def push(self, img: np.ndarray, active: bool):
        with self._lock:
            self._frame = img
            self._active = active
            self._last_push = time.time()

    # ---- worker
    def run(self):
        while self.running:
            mode = self.s.get("pc_lights", "follow")
            try:
                if mode == "leave":
                    self._release()
                    self.status = "PC lighting: left alone"
                    time.sleep(0.5)
                    continue
                if not self._connected():
                    time.sleep(0.5)
                    continue
                with self._lock:
                    img, active, age = self._frame, self._active, time.time() - self._last_push
                if img is None or not active or age > 1.0:
                    self._release()                       # RAVE is off / handing back
                    self.status = f"PC lighting: {len(self.devices)} device(s), handed back"
                    time.sleep(0.2)
                    continue
                self._take()
                if mode == "off":
                    img = np.zeros_like(img)
                self._send(img)
                self.status = (f"PC lighting: {'following the show' if mode == 'follow' else 'dark'} on "
                               + ", ".join(d.name for d, _, _ in self.devices))
                time.sleep(1 / 30)
            except Exception as e:                        # OpenRGB closed, device unplugged...
                self.status = f"PC lighting: lost OpenRGB ({type(e).__name__})"
                self._drop()
                time.sleep(1.0)
        self._release()
        self._drop()
        if self.started_server is not None:              # tidy up the OpenRGB we started
            try:
                self.started_server.terminate()
            except Exception:
                pass

    def stop(self):
        """Stop and give the devices their own lighting back before RAVE exits."""
        self.running = False
        if self.is_alive():
            self.join(timeout=2.0)

    # ---- connection
    def _connected(self) -> bool:
        if self.client is not None:
            return True
        if time.time() < self._next_try:
            return False
        self._next_try = time.time() + 5.0
        if not _port_open():
            exe = find_exe()
            if not exe:
                self.status = "PC lighting: OpenRGB is not installed (openrgb.org)"
                return False
            if not self.s.get("pc_lights_autostart", True):
                self.status = "PC lighting: start OpenRGB with its SDK server on"
                return False
            if self.started_server is None or self.started_server.poll() is not None:
                self.status = "PC lighting: starting OpenRGB…"
                flags = getattr(subprocess, "CREATE_NO_WINDOW", 0) | getattr(subprocess, "DETACHED_PROCESS", 0)
                self.started_server = subprocess.Popen(
                    [exe, "--server", "--server-host", "127.0.0.1", "--startminimized"],
                    creationflags=flags, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            for _ in range(40):                           # device detection takes a few seconds
                if _port_open():
                    break
                time.sleep(0.25)
            else:
                return False
            time.sleep(3.0)                               # let it finish detecting devices
        try:
            from openrgb import OpenRGBClient
        except ImportError:
            self.status = "PC lighting: pip install openrgb-python"
            return False
        self.client = OpenRGBClient("127.0.0.1", PORT, name="RAVE")
        self.devices = []
        for d in self.client.devices:
            names = [m.name.lower() for m in d.modes]
            if "direct" not in names:
                continue
            zones = [(z, len(z.leds)) for z in d.zones if len(z.leds) > 0]
            if zones:
                self.devices.append((d, d.active_mode, zones))
        self._taken = False
        self._last_cols = {}
        if not self.devices:
            self.status = "PC lighting: OpenRGB found no controllable devices"
        return True

    def _drop(self):
        try:
            if self.client is not None:
                self.client.disconnect()
        except Exception:
            pass
        self.client, self.devices, self._taken = None, [], False

    def _take(self):
        if self._taken:
            return
        for d, _, _ in self.devices:
            d.set_mode("direct")
        self._taken = True
        self._last_cols = {}

    def _release(self):
        """Give every device its own lighting mode back."""
        if not self._taken or self.client is None:
            return
        for d, orig, _ in self.devices:
            try:
                d.set_mode(orig)
            except Exception:
                pass
        self._taken = False

    def _send(self, img: np.ndarray):
        from openrgb.utils import RGBColor
        gain = float(self.s.get("pc_lights_brightness", 1.0))
        img = np.clip(np.asarray(img, np.float32), 0, 1)
        for d, _, zones in self.devices:
            cols = []
            for z, n in zones:
                part = _dominant(img)[None, :].repeat(n, 0) if n == 1 else _resample(img, n)
                cols.append(part)
            c = np.concatenate(cols) if cols else np.zeros((0, 3))
            out = np.clip(np.power(c * gain, 2.2) * 255 + 0.5, 0, 255).astype(np.uint8)
            key = d.id
            if key in self._last_cols and np.array_equal(self._last_cols[key], out):
                continue
            self._last_cols[key] = out
            if len(out) == len(d.leds):
                d.set_colors([RGBColor(int(r), int(g), int(b)) for r, g, b in out], fast=True)
            else:                                          # zones don't cover every LED: per zone
                i = 0
                for z, n in zones:
                    z.set_colors([RGBColor(int(r), int(g), int(b)) for r, g, b in out[i:i + n]], fast=True)
                    i += n
