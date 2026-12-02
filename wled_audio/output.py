"""Stream pixels to WLED over UDP (WLED realtime protocol, port 21324).

DRGB (protocol 2) for up to 490 LEDs, DNRGB (protocol 4, chunked) above that.
RGBW strips can get DRGBW (protocol 3, up to 367 LEDs) with the white taken out
of the colour and sent to the white LEDs (opt-in, see WLEDTarget.use_white).
The timeout byte makes WLED return to its own effect two seconds after we
stop sending, so 'hand back to WLED' is simply: stop sending.
"""
from __future__ import annotations

import json
import socket
import threading
import urllib.request

import numpy as np

WLED_PORT = 21324


class WLEDTarget:
    def __init__(self, host: str, timeout_s: int = 2):
        self.host = host.strip()
        self.timeout_s = timeout_s
        self.n: int | None = None
        self.fps = 40.0
        # bottom (stage floor) | top (truss above) | mirror | left / right (that half of the
        # floor, so two strips form one wide stage) | behind (soft backlight)
        self.position = "bottom"
        self.edge = ""                  # Screen mode: bottom | top | left | right edge of the screen
        self.mirror = False             # the strip is mounted the other way round: LED 1 at the far end
        self.span = None                # Screen mode: (start, end) of the stretch of that edge it covers, 0..1
        self.rgbw = False               # the strip has white LEDs (from WLED's info)
        self.use_white = False          # send the white part of each colour to them
        self.name = self.host
        self.online = False
        self.error = ""
        self.sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.addr = None

    def fetch_info(self) -> bool:
        try:
            with urllib.request.urlopen(f"http://{self.host}/json/info", timeout=2.5) as r:
                info = json.load(r)
            self.n = int(info["leds"]["count"])
            self.fps = float(info["leds"].get("fps") or 40.0)
            self.rgbw = bool(info["leds"].get("rgbw"))
            self.name = info.get("name", self.host)
            self.addr = (socket.gethostbyname(self.host), WLED_PORT)
            self.online = True
            self.error = ""
        except Exception as e:
            self.online = False
            self.error = str(e)
        return self.online

    def fetch_async(self, cb=None):
        def run():
            self.fetch_info()
            if cb:
                cb(self)
        threading.Thread(target=run, daemon=True).start()

    def send(self, rgb: np.ndarray):
        if not self.online or self.addr is None:
            return
        n = len(rgb)
        try:
            if self.use_white and self.rgbw and n <= 367:
                # what all three colours share is white: the white LEDs do it better (and a
                # warm blinder becomes real white light with a warm tint on top)
                c = rgb.astype(np.uint8)
                w = c.min(axis=1, keepdims=True)
                self.sock.sendto(bytes([3, self.timeout_s]) + np.hstack([c - w, w]).tobytes(), self.addr)
                return
            data = rgb.astype(np.uint8).tobytes()
            if n <= 490:
                self.sock.sendto(bytes([2, self.timeout_s]) + data, self.addr)
            else:
                per = 489
                for start in range(0, n, per):
                    chunk = rgb[start:start + per].astype(np.uint8).tobytes()
                    hdr = bytes([4, self.timeout_s, start >> 8, start & 0xFF])
                    self.sock.sendto(hdr + chunk, self.addr)
        except OSError as e:
            self.error = str(e)


def resample(rgb: np.ndarray, n: int) -> np.ndarray:
    """Stretch a rendered frame to another strip length."""
    if len(rgb) == n:
        return rgb
    src = np.linspace(0, 1, len(rgb))
    dst = np.linspace(0, 1, n)
    return np.stack([np.interp(dst, src, rgb[:, c]) for c in range(3)], axis=1)


def local_subnet() -> str | None:
    """'192.168.178.' for this PC's LAN (no packets are sent)."""
    try:
        sk = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        sk.connect(("10.255.255.255", 1))
        ip = sk.getsockname()[0]
        sk.close()
        return ip.rsplit(".", 1)[0] + "."
    except Exception:
        return None


def discover(timeout: float = 0.8) -> list[dict]:
    """Find WLED devices on the local /24 network: [{host, name, leds, ver}]."""
    import concurrent.futures as cf
    net = local_subnet()
    if not net:
        return []

    def probe(ip):
        try:
            with urllib.request.urlopen(f"http://{ip}/json/info", timeout=timeout) as r:
                j = json.load(r)
            if j.get("brand") == "WLED" or "leds" in j:
                return dict(host=ip, name=j.get("name", "WLED"), leds=j["leds"].get("count"), ver=j.get("ver"))
        except Exception:
            return None
    with cf.ThreadPoolExecutor(64) as ex:
        found = [r for r in ex.map(probe, [f"{net}{i}" for i in range(1, 255)]) if r]
    return sorted(found, key=lambda d: [int(x) for x in d["host"].split(".")])
