"""Colour palettes (gradients sampled into 256-entry lookup tables)."""
from __future__ import annotations

import colorsys

import numpy as np


def _hex(h: str) -> tuple[float, float, float]:
    h = h.lstrip("#")
    return tuple(int(h[i:i + 2], 16) / 255.0 for i in (0, 2, 4))


class Palette:
    def __init__(self, name: str, stops: list[str] | None = None, lut: np.ndarray | None = None,
                 cyclic: bool = True):
        self.name = name
        if lut is None:
            cols = np.array([_hex(s) for s in stops], np.float32)
            if cyclic:
                cols = np.vstack([cols, cols[:1]])
            pos = np.linspace(0, 1, len(cols))
            x = np.linspace(0, 1, 256)
            lut = np.stack([np.interp(x, pos, cols[:, c]) for c in range(3)], axis=1)
        self.lut = lut.astype(np.float32)

    def __call__(self, t) -> np.ndarray:
        """Sample colours at t (scalar or array, wraps around)."""
        t = np.asarray(t, np.float32)
        idx = (np.mod(t, 1.0) * 255.0).astype(np.int32)
        return self.lut[idx]

    def blend(self, other: "Palette", a: float) -> "Palette":
        return Palette(other.name, lut=self.lut * (1 - a) + other.lut * a)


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
