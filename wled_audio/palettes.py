"""Colour palettes (gradients sampled into 256-entry lookup tables)."""
from __future__ import annotations

import colorsys
import math

import numpy as np


def _hex(h: str) -> tuple[float, float, float]:
    h = h.lstrip("#")
    return tuple(int(h[i:i + 2], 16) / 255.0 for i in (0, 2, 4))


# ---- OKLab: a colour space where equal steps look equal, so blends keep their brightness and
# saturation instead of dipping through grey-brown the way RGB blends do
_M1 = np.array([[0.4122214708, 0.5363325363, 0.0514459929], [0.2119034982, 0.6806995451, 0.1073969566],
                [0.0883024619, 0.2817188376, 0.6299787005]])
_M2 = np.array([[0.2104542553, 0.7936177850, -0.0040720468], [1.9779984951, -2.4285922050, 0.4505937099],
                [0.0259040371, 0.7827717662, -0.8086757660]])
_M1I, _M2I = np.linalg.inv(_M1), np.linalg.inv(_M2)


def to_lab(rgb) -> np.ndarray:
    c = np.clip(np.asarray(rgb, np.float64), 0, 1)
    lin = np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)
    return np.cbrt(lin @ _M1.T) @ _M2.T


def _lab_to_lin(lab) -> np.ndarray:
    return ((np.asarray(lab, np.float64) @ _M2I.T) ** 3) @ _M1I.T


def from_lab(lab) -> np.ndarray:
    lin = np.clip(_lab_to_lin(lab), 0, 1)
    return np.where(lin <= 0.0031308, lin * 12.92, 1.055 * lin ** (1 / 2.4) - 0.055).astype(np.float32)


def _from_lch(L, C, h) -> np.ndarray:
    """OKLCH -> sRGB; colours outside the gamut lose chroma (not hue) until they fit."""
    lo, hi = np.zeros_like(C), np.ones_like(C)
    for _ in range(14):
        k = (lo + hi) / 2
        lin = _lab_to_lin(np.stack([L, C * k * np.cos(h), C * k * np.sin(h)], -1))
        ok = ((lin > -1e-4) & (lin < 1 + 1e-4)).all(-1)
        lo, hi = np.where(ok, k, lo), np.where(ok, hi, k)
    return from_lab(np.stack([L, C * lo * np.cos(h), C * lo * np.sin(h)], -1))


def _gradient(cols: np.ndarray, size: int = 256) -> np.ndarray:
    """A gradient through the stops along the hue circle (red -> blue goes through magenta,
    not through grey). Black, white and grey stops take the hue of their neighbour."""
    lab = to_lab(cols)
    L, C, h = lab[:, 0], np.hypot(lab[:, 1], lab[:, 2]), np.arctan2(lab[:, 2], lab[:, 1])
    x = np.linspace(0, len(cols) - 1, size)
    i = np.minimum(x.astype(int), len(cols) - 2)
    t = x - i
    h0, h1 = h[i], h[i + 1]
    h0 = np.where(C[i] < 0.03, h1, h0)
    h1 = np.where(C[i + 1] < 0.03, h0, h1)
    dh = (h1 - h0 + np.pi) % (2 * np.pi) - np.pi
    return _from_lch(L[i] + (L[i + 1] - L[i]) * t, C[i] + (C[i + 1] - C[i]) * t, h0 + dh * t)


def _hue_gap(a, b) -> float:
    """0 (same hue) .. 1 (opposite) between two OKLab colours; greys count as far from colours."""
    ca, cb = math.hypot(a[1], a[2]), math.hypot(b[1], b[2])
    if ca < 0.03 or cb < 0.03:
        return 0.5 if abs(ca - cb) > 0.05 else 0.0
    d = abs(math.atan2(a[2], a[1]) - math.atan2(b[2], b[1])) % (2 * math.pi)
    return min(d, 2 * math.pi - d) / math.pi


def _pick_roles(cols: np.ndarray) -> np.ndarray:
    """Key, fill and accent colour of a palette, the way a lighting designer uses a few
    colours at a time: the key is the first vivid stop, the fill the vivid stop furthest
    from it in hue, the accent the stop unlike both (or a pale tint of the key)."""
    lab = to_lab(cols)
    vivid = np.hypot(lab[:, 1], lab[:, 2]) * (0.4 + lab[:, 0])
    lead = vivid * np.where(lab[:, 0] >= 0.45, 1.0, 0.4)       # a key light is not a dark colour
    key = int(np.argmax(lead >= 0.6 * lead.max()))
    rest = [i for i in range(len(cols)) if i != key]
    fill = max(rest, key=lambda i: (0.25 + _hue_gap(lab[i], lab[key])) * (vivid[i] + 0.12 * lab[i, 0]))         if rest else key
    rest = [i for i in rest if i != fill]
    acc, gap = None, 0.0
    for i in rest:
        g = min(_hue_gap(lab[i], lab[key]), _hue_gap(lab[i], lab[fill])) * (0.5 + lab[i, 0])
        if g > gap:
            acc, gap = i, g
    if acc is None or gap < 0.06:
        tint = lab[key] * np.array([1.0, 0.45, 0.45]) + np.array([0.6 * (1 - lab[key, 0]), 0, 0])
        return np.stack([cols[key], cols[fill], from_lab(tint)]).astype(np.float32)
    return np.stack([cols[key], cols[fill], cols[acc]]).astype(np.float32)


def _swatches(cols: np.ndarray, size: int = 256) -> np.ndarray:
    """A stepped lookup table: each stop holds its own colour, with a short blend to the
    next. Random samples land on the palette's real colours, not on in-between ones."""
    k = len(cols)
    lab = to_lab(cols)
    pos = np.arange(size) / size * k
    i = pos.astype(int) % k
    fr = pos - np.floor(pos)
    t = np.clip((fr - 0.85) / 0.3, 0, 0.5) - np.clip((0.15 - fr) / 0.3, 0, 0.5)   # -0.5 .. 0.5
    j = np.where(t >= 0, (i + 1) % k, (i - 1) % k)
    a = np.abs(t)[:, None]
    return from_lab(lab[i] * (1 - a) + lab[j] * a)


class Palette:
    """lut: the smooth gradient (pal(t)); sw: the stepped colours (pal.swatch(t), one stop per
    pal.step); roles: key / fill / accent colour."""

    def __init__(self, name: str, stops: list[str] | None = None, lut: np.ndarray | None = None,
                 cyclic: bool = True, sw: np.ndarray | None = None, roles: np.ndarray | None = None,
                 step: float = 0.25):
        self.name = name
        self._lab = None
        if lut is None:
            cols = np.array([_hex(s) for s in stops], np.float32)
            lut = _gradient(np.vstack([cols, cols[:1]]) if cyclic else cols)
        self.lut = np.asarray(lut, np.float32)
        if sw is None:
            if stops is None:                      # a ready-made table (rainbow): six even samples
                cols = self.lut[np.arange(6) * 256 // 6]
            cols = cols[np.sort(np.unique(cols.round(3), axis=0, return_index=True)[1])]
            lit = cols[cols.max(axis=1) >= 0.3]    # near-black stops are no colour for a spark
            cols = lit if len(lit) >= 2 else cols
            sw, roles, step = _swatches(cols), _pick_roles(cols), 1.0 / len(cols)
        self.sw, self.roles, self.step = sw, roles, step

    def __call__(self, t) -> np.ndarray:
        """Sample the gradient at t (scalar or array, wraps around)."""
        t = np.asarray(t, np.float32)
        idx = (np.mod(t, 1.0) * 255.0).astype(np.int32)
        return self.lut[idx]

    def swatch(self, t) -> np.ndarray:
        """One of the palette's own colours at t (wraps; a new colour every `step`)."""
        t = np.asarray(t, np.float32)
        return self.sw[(np.mod(t, 1.0) * 255.0).astype(np.int32)]

    def _all_lab(self) -> np.ndarray:
        if self._lab is None:
            self._lab = to_lab(np.vstack([self.lut, self.sw, self.roles]))
        return self._lab

    def blend(self, other: "Palette", a: float) -> "Palette":
        mix = from_lab(self._all_lab() * (1 - a) + other._all_lab() * a)
        return Palette(other.name, lut=mix[:256], sw=mix[256:512], roles=mix[512:],
                       step=other.step if a >= 0.5 else self.step)


def _rainbow() -> Palette:
    x = np.linspace(0, 1, 256)
    lut = np.array([colorsys.hsv_to_rgb(h, 1, 1) for h in x], np.float32)
    return Palette("rainbow", lut=lut)


PALETTES: dict[str, Palette] = {p.name: p for p in [
    # electronic
    Palette("neon", ["#00f0ff", "#0055ff", "#8a00ff", "#ff00c8"]),
    Palette("cyber", ["#ff006e", "#8338ec", "#3a86ff", "#00f5d4"]),
    Palette("acid", ["#39ff14", "#00ffd5", "#0066ff", "#00ff88"]),
    Palette("laser", ["#ff0040", "#ff00ff", "#4000ff", "#ff0090"]),
    Palette("aurora", ["#00ff9c", "#00c2ff", "#7a00ff", "#ff00a8"]),
    # hip-hop / r&b
    Palette("gold_purple", ["#ffb000", "#ff5e00", "#9d00ff", "#3c00a0"]),
    Palette("amber_night", ["#ff2a00", "#ff8c00", "#ffd000", "#600000"]),
    Palette("royal", ["#5b00ff", "#c800ff", "#ffcc00", "#2000a0"]),
    # rock / metal
    Palette("fire", ["#000000", "#600000", "#ff1000", "#ff7000", "#ffd040", "#ffffd0"], cyclic=False),
    Palette("blood", ["#200000", "#c00000", "#ff2000", "#ff8060", "#ffffff"], cyclic=False),
    Palette("ice_steel", ["#ffffff", "#80c0ff", "#0040ff", "#000a40"]),
    Palette("rockstar", ["#ff1e00", "#ff7b00", "#ffe0b0", "#0050ff"]),
    # pop / latin
    Palette("candy", ["#ff4fd8", "#ffd23f", "#3df5ff", "#b388ff"]),
    Palette("sunset", ["#ff3c00", "#ff007b", "#8f00ff", "#ffb347"]),
    _rainbow(),
    Palette("tropical", ["#00e676", "#ffea00", "#ff3d00", "#00b0ff"]),
    Palette("carnival", ["#ff006a", "#ffbe0b", "#00f5a0", "#3a0ca3"]),
    # chill / classical / jazz / acoustic
    Palette("ocean", ["#001aff", "#00b4d8", "#48cae4", "#90e0ef", "#023e8a"]),
    Palette("lavender", ["#7f5af0", "#b8a1ff", "#ff8fab", "#2cb1bc"]),
    Palette("midnight", ["#0b1d51", "#3e5c9a", "#c0d6ff", "#f6f7ff"]),
    Palette("forest", ["#2d6a4f", "#95d5b2", "#d8f3dc", "#e9c46a"]),
    Palette("candle", ["#ff7b00", "#ffb347", "#ffe0a3", "#ff4d00"]),
    Palette("ivory_gold", ["#fff1d0", "#ffc857", "#e9724c", "#8b1e3f"]),
    Palette("jazz_club", ["#ff9f1c", "#b5179e", "#3a0ca3", "#4361ee"]),
    Palette("smoky_blue", ["#1b3a6b", "#4a7bd0", "#ffb703", "#fb8500"]),
    Palette("wine", ["#5e0b15", "#90323d", "#d9cab3", "#bc8034"]),
    Palette("woodland", ["#ff9f43", "#ffd59e", "#6ab04c", "#2e86de"]),
    # concert stage looks
    Palette("stage_red_blue", ["#ff0030", "#ff0030", "#0030ff", "#0030ff"]),
    Palette("uv", ["#6a00ff", "#ff00e6", "#00e5ff", "#3a00ff"]),
    Palette("golden_hour", ["#ffcf70", "#ff8c42", "#ff3c38", "#ffb000"]),
    Palette("mint_rose", ["#3cffd0", "#ff6fae", "#ffffff", "#7affea"]),
    Palette("electric_lime", ["#c6ff00", "#00ffa3", "#0047ff", "#7dff00"]),
    Palette("deep_sea", ["#000b3d", "#003cff", "#00d5ff", "#0affc2"]),
    Palette("sakura", ["#ffb7c5", "#ff6f91", "#c9f0ff", "#fff0f5"]),
    Palette("noir", ["#ffffff", "#5a5a6a", "#ff0033", "#202030"]),
    Palette("toxic", ["#00ff40", "#003010", "#a0ff00", "#00ffa0"]),
    Palette("magma", ["#1a0000", "#ff2e00", "#ffae00", "#ff0055"]),
]}

# mood of each palette: -1 dark / moody .. +1 bright / happy
PALETTE_MOOD = {
    "neon": 0.2, "cyber": 0.1, "acid": 0.5, "laser": 0.0, "aurora": 0.3, "gold_purple": 0.3,
    "amber_night": 0.0, "royal": 0.1, "fire": 0.0, "blood": -0.8, "ice_steel": -0.3, "rockstar": 0.2,
    "candy": 0.9, "sunset": 0.6, "rainbow": 0.9, "tropical": 0.9, "carnival": 0.8, "ocean": -0.1,
    "lavender": 0.3, "midnight": -0.6, "forest": 0.3, "candle": 0.4, "ivory_gold": 0.3, "jazz_club": 0.0,
    "smoky_blue": -0.3, "wine": -0.4, "woodland": 0.5, "stage_red_blue": -0.1, "uv": 0.0,
    "golden_hour": 0.6, "mint_rose": 0.7, "electric_lime": 0.6, "deep_sea": -0.5, "sakura": 0.6,
    "noir": -0.7, "toxic": -0.2, "magma": -0.4,
}


def chroma_color(pc: int) -> np.ndarray:
    """Pitch class -> colour, ordered around the circle of fifths so
    harmonically related notes get neighbouring hues."""
    h = ((pc * 7) % 12) / 12.0
    return np.array(colorsys.hsv_to_rgb(h, 0.85, 1.0), np.float32)


CHROMA_COLORS = np.stack([chroma_color(i) for i in range(12)])


def resolve(spec: str) -> Palette:
    """A palette name, or 'blend:a:b:t' (a blended step of a colour journey)."""
    if spec in PALETTES:
        return PALETTES[spec]
    if spec.startswith("blend:"):
        _, a, b, t = spec.split(":")
        pal = PALETTES[a].blend(PALETTES[b], float(t))
        pal.name = spec
        return pal
    raise KeyError(spec)


def valid(spec: str) -> bool:
    try:
        resolve(spec)
        return True
    except Exception:
        return False


def brightness(name: str) -> float:
    lut = PALETTES[name].lut
    lum = lut @ np.array([0.2126, 0.7152, 0.0722], np.float32)
    sat = (lut.max(axis=1) - lut.min(axis=1)) / (lut.max(axis=1) + 1e-6)
    return float(0.7 * lum.mean() + 0.3 * sat.mean())


def hue(name: str) -> float:
    """Average hue (0..1) of a palette, weighted by saturation."""
    lut = PALETTES[name].lut
    hs = np.array([colorsys.rgb_to_hsv(*c) for c in lut[::8]])
    w = hs[:, 1] * hs[:, 2] + 1e-6
    ang = hs[:, 0] * 2 * np.pi
    return float((np.arctan2((np.sin(ang) * w).sum(), (np.cos(ang) * w).sum()) / (2 * np.pi)) % 1.0)


def hue_dist(a: str, b: str) -> float:
    d = abs(hue(a) - hue(b))
    return min(d, 1 - d) * 2          # 0 same hue .. 1 opposite
