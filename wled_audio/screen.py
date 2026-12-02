"""Screen capture for ambient light (like HyperHDR), with HDR support.

Capture uses the DXGI Desktop Duplication API (IDXGIOutput5.DuplicateOutput1)
asking for FP16 frames first. On an HDR desktop Windows then hands over the
real scRGB image (linear light, 1.0 = 80 nits) instead of squashing it into
washed-out 8-bit SDR. We tone-map it ourselves using the monitor's
'SDR content brightness' level, so the LEDs match what you see.

Only a few dozen rows of the screen are copied off the GPU each frame (the
bottom band plus rows above it for black-bar detection), so 60 fps capture of
a 4K HDR screen costs very little CPU.
"""
from __future__ import annotations

import ctypes
import threading
import time
from ctypes import wintypes

import numpy as np

try:
    import comtypes
    from dxcam._libs.d3d11 import (D3D11_BOX, D3D11_CPU_ACCESS_READ, D3D11_TEXTURE2D_DESC,
                                   D3D11_USAGE_STAGING, ID3D11Texture2D)
    from dxcam._libs.dxgi import (DXGI_MAPPED_RECT, DXGI_OUTDUPL_FRAME_INFO, IDXGIOutput5,
                                  IDXGIOutputDuplication, IDXGIResource, IDXGISurface)
    from dxcam.core.device import Device
    from dxcam.util.io import enum_dxgi_adapters
    AVAILABLE = True
except Exception:  # pragma: no cover
    AVAILABLE = False

FMT_FP16 = 10        # DXGI_FORMAT_R16G16B16A16_FLOAT (scRGB on HDR desktops)
FMT_BGRA8 = 87       # DXGI_FORMAT_B8G8R8A8_UNORM
COLORSPACE_HDR10 = 12  # DXGI_COLOR_SPACE_RGB_FULL_G2084_NONE_P2020
WAIT_TIMEOUT = 0x887A0027
ACCESS_LOST = 0x887A0026


# ----------------------------------------------------------------------------- HDR info
class DXGI_OUTPUT_DESC1(ctypes.Structure):
    _fields_ = [("DeviceName", wintypes.WCHAR * 32), ("DesktopCoordinates", wintypes.RECT),
                ("AttachedToDesktop", wintypes.BOOL), ("Rotation", wintypes.UINT),
                ("Monitor", wintypes.HMONITOR), ("BitsPerColor", wintypes.UINT),
                ("ColorSpace", wintypes.UINT), ("RedPrimary", ctypes.c_float * 2),
                ("GreenPrimary", ctypes.c_float * 2), ("BluePrimary", ctypes.c_float * 2),
                ("WhitePoint", ctypes.c_float * 2), ("MinLuminance", ctypes.c_float),
                ("MaxLuminance", ctypes.c_float), ("MaxFullFrameLuminance", ctypes.c_float)]


if AVAILABLE:
    class IDXGIOutput6(IDXGIOutput5):
        _iid_ = comtypes.GUID("{068346e8-aaec-4b84-add7-137f513f77a1}")
        _methods_ = [
            comtypes.STDMETHOD(comtypes.HRESULT, "GetDesc1", [ctypes.POINTER(DXGI_OUTPUT_DESC1)]),
            comtypes.STDMETHOD(comtypes.HRESULT, "CheckHardwareCompositionSupport",
                               [ctypes.POINTER(wintypes.UINT)]),
        ]


class _LUID(ctypes.Structure):
    _fields_ = [("LowPart", wintypes.DWORD), ("HighPart", wintypes.LONG)]


class _PathSource(ctypes.Structure):
    _fields_ = [("adapterId", _LUID), ("id", ctypes.c_uint32), ("modeInfoIdx", ctypes.c_uint32),
                ("statusFlags", ctypes.c_uint32)]


class _PathTarget(ctypes.Structure):
    _fields_ = [("adapterId", _LUID), ("id", ctypes.c_uint32), ("modeInfoIdx", ctypes.c_uint32),
                ("outputTechnology", ctypes.c_uint32), ("rotation", ctypes.c_uint32),
                ("scaling", ctypes.c_uint32), ("refreshNum", ctypes.c_uint32), ("refreshDen", ctypes.c_uint32),
                ("scanLineOrdering", ctypes.c_uint32), ("targetAvailable", wintypes.BOOL),
                ("statusFlags", ctypes.c_uint32)]


class _PathInfo(ctypes.Structure):
    _fields_ = [("sourceInfo", _PathSource), ("targetInfo", _PathTarget), ("flags", ctypes.c_uint32)]


class _Header(ctypes.Structure):
    _fields_ = [("type", ctypes.c_uint32), ("size", ctypes.c_uint32), ("adapterId", _LUID), ("id", ctypes.c_uint32)]


class _SourceName(ctypes.Structure):
    _fields_ = [("header", _Header), ("viewGdiDeviceName", wintypes.WCHAR * 32)]


class _SdrWhite(ctypes.Structure):
    _fields_ = [("header", _Header), ("SDRWhiteLevel", ctypes.c_ulong)]


def sdr_white_nits(gdi_name: str) -> float | None:
    """Windows 'SDR content brightness' for a display, in nits (HDR mode only)."""
    try:
        u = ctypes.windll.user32
        npaths, nmodes = ctypes.c_uint32(), ctypes.c_uint32()
        if u.GetDisplayConfigBufferSizes(2, ctypes.byref(npaths), ctypes.byref(nmodes)):
            return None
        paths = (_PathInfo * npaths.value)()
        modes = (ctypes.c_byte * (64 * nmodes.value))()
        if u.QueryDisplayConfig(2, ctypes.byref(npaths), paths, ctypes.byref(nmodes), modes, None):
            return None
        for p in paths[: npaths.value]:
            sn = _SourceName()
            sn.header.type, sn.header.size = 1, ctypes.sizeof(_SourceName)
            sn.header.adapterId, sn.header.id = p.sourceInfo.adapterId, p.sourceInfo.id
            if u.DisplayConfigGetDeviceInfo(ctypes.byref(sn)) or sn.viewGdiDeviceName != gdi_name:
                continue
            sw = _SdrWhite()
            sw.header.type, sw.header.size = 11, ctypes.sizeof(_SdrWhite)
            sw.header.adapterId, sw.header.id = p.targetInfo.adapterId, p.targetInfo.id
            if u.DisplayConfigGetDeviceInfo(ctypes.byref(sw)) == 0 and sw.SDRWhiteLevel:
                return sw.SDRWhiteLevel / 1000.0 * 80.0
    except Exception:
        pass
    return None


def list_monitors() -> list[dict]:
    """[{name, label, width, height, primary}] for every DXGI output."""
    out = []
    if not AVAILABLE:
        return out
    try:
        for adapter in enum_dxgi_adapters():
            dev = Device(adapter)
            gpu = dev.desc.Description
            for o in dev.enum_outputs():
                d = DXGI_OUTPUT_DESC1()
                try:
                    o.QueryInterface(IDXGIOutput6).GetDesc1(ctypes.byref(d))
                except Exception:
                    continue
                r = d.DesktopCoordinates
                w, h = r.right - r.left, r.bottom - r.top
                hdr = d.ColorSpace == COLORSPACE_HDR10
                out.append(dict(name=d.DeviceName, width=w, height=h, primary=(r.left == 0 and r.top == 0),
                                hdr=hdr, gpu=gpu,
                                label=f"{d.DeviceName.replace(chr(92) * 2 + '.' + chr(92), '')}  ·  {w}×{h}"
                                      + ("  ·  HDR" if hdr else "") + ("  ·  main" if r.left == 0 and r.top == 0 else "")))
    except Exception:
        pass
    return out


class _MONITORINFO(ctypes.Structure):
    _fields_ = [("cbSize", wintypes.DWORD), ("rcMonitor", wintypes.RECT), ("rcWork", wintypes.RECT),
                ("dwFlags", wintypes.DWORD)]


def visible_bottom(hmonitor) -> float:
    """Fraction of the monitor height above the taskbar, or 1.0 when the
    foreground window is fullscreen (game, video) and the taskbar is hidden."""
    try:
        u = ctypes.windll.user32
        mi = _MONITORINFO()
        mi.cbSize = ctypes.sizeof(_MONITORINFO)
        if not u.GetMonitorInfoW(wintypes.HMONITOR(hmonitor), ctypes.byref(mi)):
            return 1.0
        m, w = mi.rcMonitor, mi.rcWork
        fg = u.GetForegroundWindow()
        r = wintypes.RECT()
        if fg and u.GetWindowRect(fg, ctypes.byref(r)):
            if r.left <= m.left and r.top <= m.top and r.right >= m.right and r.bottom >= m.bottom:
                return 1.0
        h = m.bottom - m.top
        return max(0.5, min(1.0, (w.bottom - m.top) / h)) if h > 0 else 1.0
    except Exception:
        return 1.0


# ----------------------------------------------------------------------------- grabber
class ScreenGrabber:
    """Desktop duplication of one monitor; returns sampled rows as linear light
    where 1.0 = SDR white (HDR highlights go above 1.0)."""

    def __init__(self, monitor: str = ""):
        self.monitor = monitor          # "\\.\DISPLAY1"; "" = main screen
        self.dupl = None
        self.device = None
        self.staging = None
        self.stage_key = None
        self.hdr = False
        self.fmt = None
        self.name = ""
        self.size = (0, 0)
        self.white = 200.0
        self.peak = 1000.0
        self.hmonitor = None
        self.error = ""

    def open(self):
        self.close()
        target = None
        for adapter in enum_dxgi_adapters():
            dev = Device(adapter)
            for o in dev.enum_outputs():
                d = DXGI_OUTPUT_DESC1()
                o6 = o.QueryInterface(IDXGIOutput6)
                o6.GetDesc1(ctypes.byref(d))
                r = d.DesktopCoordinates
                is_main = r.left == 0 and r.top == 0
                if (self.monitor and d.DeviceName == self.monitor) or (not self.monitor and is_main):
                    target = (dev, o6, d)
                    break
            if target:
                break
        if not target:
            raise RuntimeError("Monitor not found")
        dev, o6, d = target
        self.device = dev
        self.hmonitor = d.Monitor
        self.name = d.DeviceName
        r = d.DesktopCoordinates
        self.size = (r.right - r.left, r.bottom - r.top)
        self.hdr = d.ColorSpace == COLORSPACE_HDR10
        self.peak = float(d.MaxLuminance or 1000.0)
        self.white = (sdr_white_nits(d.DeviceName) or 200.0) if self.hdr else 80.0
        self.dupl = ctypes.POINTER(IDXGIOutputDuplication)()
        fmts = (wintypes.UINT * 2)(FMT_FP16, FMT_BGRA8)
        o6.DuplicateOutput1(ctypes.cast(dev.device, ctypes.c_void_p), 0, 2, fmts, ctypes.byref(self.dupl))
        self.error = ""

    def close(self):
        self.dupl = None
        self.staging = None
        self.stage_key = None

    def grab(self, rows_frac: np.ndarray, timeout_ms: int = 20):
        """Copy the given rows (fractions 0..1 of the height) and return
        (rows, width, 3) float32 linear light, or None when nothing changed."""
        if self.dupl is None:
            self.open()
        info = DXGI_OUTDUPL_FRAME_INFO()
        res = ctypes.POINTER(IDXGIResource)()
        try:
            self.dupl.AcquireNextFrame(timeout_ms, ctypes.byref(info), ctypes.byref(res))
        except comtypes.COMError as e:
            code = e.hresult & 0xFFFFFFFF
            if code == WAIT_TIMEOUT:
                return None
            self.close()          # access lost (mode change, UAC, fullscreen switch): reopen next time
            raise
        try:
            if info.LastPresentTime == 0 and self.stage_key is not None:
                return None       # only the mouse moved
            tex = res.QueryInterface(ID3D11Texture2D)
            desc = D3D11_TEXTURE2D_DESC()
            tex.GetDesc(ctypes.byref(desc))
            W, H = desc.Width, desc.Height
            ys = np.clip((rows_frac * H).astype(int), 0, H - 1)
            key = (W, len(ys), desc.Format)
            if self.stage_key != key:
                sd = D3D11_TEXTURE2D_DESC()
                sd.Width, sd.Height, sd.MipLevels, sd.ArraySize = W, len(ys), 1, 1
                sd.Format = desc.Format
                sd.SampleDesc.Count, sd.SampleDesc.Quality = 1, 0
                sd.Usage, sd.CPUAccessFlags, sd.BindFlags, sd.MiscFlags = D3D11_USAGE_STAGING, D3D11_CPU_ACCESS_READ, 0, 0
                self.staging = ctypes.POINTER(ID3D11Texture2D)()
                self.device.device.CreateTexture2D(ctypes.byref(sd), None, ctypes.byref(self.staging))
                self.surface = self.staging.QueryInterface(IDXGISurface)
                self.stage_key = key
            self.fmt = desc.Format
            ctx = self.device.im_context
            box = D3D11_BOX()
            for k, y in enumerate(ys):
                box.left, box.top, box.front, box.right, box.bottom, box.back = 0, int(y), 0, W, int(y) + 1, 1
                ctx.CopySubresourceRegion(self.staging, 0, 0, k, 0, tex, 0, ctypes.byref(box))
        finally:
            try:
                self.dupl.ReleaseFrame()
            except Exception:
                pass
        rect = DXGI_MAPPED_RECT()
        self.surface.Map(ctypes.byref(rect), 1)
        try:
            n = len(ys)
            bpp = 8 if self.fmt == FMT_FP16 else 4
            raw = ctypes.string_at(rect.pBits, rect.Pitch * n)
        finally:
            self.surface.Unmap()
        if self.fmt == FMT_FP16:
            a = np.frombuffer(raw, np.float16).reshape(n, rect.Pitch // 8, 4)[:, :W:2, :3]
            lin = a.astype(np.float32) * (80.0 / self.white)          # scRGB -> 1.0 = SDR white
            return np.maximum(lin, 0.0)                                # drop out-of-gamut negatives
        a = np.frombuffer(raw, np.uint8).reshape(n, rect.Pitch // 4, 4)[:, :W:2, 2::-1]
        return (a.astype(np.float32) / 255.0) ** 2.2                    # sRGB -> linear


# ----------------------------------------------------------------------------- ambilight
class Ambilight:
    """Turns captured rows into LED colours: black-bar detection, zone
    averaging in linear light, HDR highlight roll-off, saturation and
    smoothing (HyperHDR-style)."""

    SAMPLE_TOP = 0.55      # rows sampled from 55 % of the height to the bottom
    NROWS = 40

    SIDE_ROWS = 72         # a strip beside the screen: rows from top to bottom, read at that edge

    def __init__(self, edge: str = "bottom"):
        # "bottom": strip under the screen; "top": above it; "left" / "right": beside it
        # (LED 1 at the top of the screen, like LED 1 on the left for a strip under it)
        self.edge = edge
        self.rows = (np.linspace(self.SAMPLE_TOP, 0.999, self.NROWS) if edge == "bottom"
                     else np.linspace(0.001, 0.30, 14) if edge == "top"
                     else np.linspace(0.004, 0.996, self.SIDE_ROWS))
        self.out = None
        self.glide = None            # the smoothed light that is sent on
        self.bar = 0.0               # detected letterbox bar height (fraction)
        self._cand = 0.0
        self._cand_n = 0
        self.band_img = None         # small preview of the captured band for the UI
        self.limit = 1.0             # bottom of the usable picture (above a visible taskbar)

    def _detect_bar(self, lin: np.ndarray, threshold: float):
        ok = self.rows <= self.limit + 1e-3                              # rows above a visible taskbar
        rows = self.rows[ok]
        lum = lin[ok] @ np.array([0.2126, 0.7152, 0.0722], np.float32)   # (rows, cols)
        p95 = np.percentile(lum, 95, axis=1)
        if len(rows) == 0 or p95.max() < threshold * 2:   # (almost) black frame: keep what we have
            return
        bright = np.where(p95 > threshold)[0]
        last = bright.max()                    # lowest row with content
        # bar height measured from the bottom of the usable picture
        bar = 0.0 if last >= len(rows) - 1 else max(0.0, self.limit - rows[last + 1])
        bar = min(bar, 0.25)
        if bar < self.bar - 0.01:              # content appeared in the bar: drop it at once
            self.bar, self._cand_n = bar, 0
            return
        if abs(bar - self._cand) < 0.012:
            self._cand_n += 1
        else:
            self._cand, self._cand_n = bar, 1
        if self._cand_n >= 30 and abs(self._cand - self.bar) > 0.005:   # ~0.5 s of a stable bar
            self.bar = self._cand

    @staticmethod
    def _smooth(x, a, b):
        t = np.clip((x - a) / (b - a), 0.0, 1.0)
        return t * t * (3 - 2 * t)

    def _white_weights(self, band: np.ndarray, edges: np.ndarray, strength: float = 0.88) -> np.ndarray:
        """Per-pixel weights that tame white/grey *detail* (text, menus, UI)
        while keeping colour, large bright areas and HDR highlights.

        * neutral: how grey/white and how bright a pixel is (colour always counts)
        * per LED zone: 'area-ness' = bright-neutral coverage high AND few edges.
          Text is many thin strokes: partial coverage and lots of sharp edges.
        * HDR: pixels brighter than SDR white are real light, never tamed.
        """
        P = np.sqrt(np.clip(band, 0.0, 1.0))                    # ~perceptual, cheap
        Y = P @ np.array([0.2126, 0.7152, 0.0722], np.float32)    # (r, cols)
        mx, mn = P.max(axis=-1), P.min(axis=-1)
        sat = (mx - mn) / (mx + 1e-4)
        neutral = np.clip((0.22 - sat) / 0.14, 0.0, 1.0) * self._smooth(Y, 0.12, 0.4)   # pastels count as colour
        lin_y = band @ np.array([0.2126, 0.7152, 0.0722], np.float32)
        neutral *= 1.0 - self._smooth(lin_y, 1.05, 1.4)           # HDR highlights stay
        # horizontal edge strength (text strokes); rows are too sparse for vertical edges
        ed = np.zeros_like(Y)
        ed[:, 1:] = np.abs(np.diff(Y, axis=1))
        cols = Y.shape[1]
        # per-zone statistics via cumulative sums over columns
        def zone_mean(per_col):
            cs = np.concatenate([[0.0], np.cumsum(per_col)])
            hi = np.maximum(edges[1:], edges[:-1] + 1)
            return (cs[np.minimum(hi, cols)] - cs[edges[:-1]]) / np.maximum(1, hi - edges[:-1])
        cov = zone_mean(neutral.mean(axis=0))
        edge = zone_mean(ed.mean(axis=0))
        area = self._smooth(cov, 0.45, 0.8) * (1.0 - self._smooth(edge, 0.035, 0.11))
        # spread zone values back to columns (outside the strip range: treat as detail)
        zidx = np.clip(np.searchsorted(edges, np.arange(cols), side="right") - 1, 0, len(area) - 1)
        area_col = area[zidx]
        return 1.0 - strength * neutral * (1.0 - area_col)[None, :]

    def process(self, lin: np.ndarray, n: int, s: dict, dt: float, aspect: float = 16 / 9,
                part=None, detect: bool = True) -> np.ndarray:
        """part: (a, b), the stretch of this edge the strip covers, as fractions of the screen's
        width (bottom, top) or height (left, right); None = the Screen page's start / end.
        detect=False: use the black bars (self.bar) another sampler measured."""
        depth = s.get("screen_depth", 0.12)
        span = None
        if self.edge in ("left", "right"):
            # a band as wide as the bottom band is high, down the side of the picture (inside
            # letterbox bars and above the taskbar; self.bar / self.limit come from the bottom strip)
            cols = lin.shape[1]
            k = max(1, int(round(cols * min(0.4, depth / max(aspect, 0.5)))))
            side = lin[:, :k] if self.edge == "left" else lin[:, cols - k:]
            pad = 0.012 if self.bar > 0 else 0.0
            lo = int(np.searchsorted(self.rows, self.bar + pad))
            hi = int(np.searchsorted(self.rows, self.limit - self.bar - pad))
            lo = min(lo, len(self.rows) - 1)
            hi = max(lo + 1, hi)
            if part is not None:                         # the strip covers part of the side
                lo, hi = (int(np.clip(np.searchsorted(self.rows, v), lo, hi)) for v in part)
                hi = max(lo + 1, hi)
            span = (lo, hi)
            sel = None
        elif self.edge == "top":
            # letterbox bars are symmetric: the bottom strip's detected bar is used (self.bar set by the worker)
            top = self.bar + (0.012 if self.bar > 0 else 0.0)
            sel = (self.rows >= top - 1e-3) & (self.rows <= top + depth)
            if not sel.any():
                sel[0] = True
        else:
            if not detect:
                pass
            elif s.get("screen_blackbars", True):
                self._detect_bar(lin, 0.0025)
            else:
                self.bar = 0.0
            bottom = self.limit - self.bar - (0.012 if self.bar > 0 else 0.0)   # stay clear of the bar edge
            sel = (self.rows >= bottom - depth) & (self.rows <= bottom + 1e-3)
            if not sel.any():
                sel[-1] = True
        if span is not None:
            band = side.transpose(1, 0, 2)                   # (k, rows, 3): along the strip = down the screen
            cols = band.shape[1]
        else:
            band = lin[sel]                                  # (r, cols, 3)
            cols = band.shape[1]
            h0, h1 = part if part is not None else (s.get("screen_hstart", 0.0), s.get("screen_hend", 1.0))
            span = (h0 * cols, h1 * cols)
        edges = np.linspace(span[0], span[1], n + 1).astype(int)
        edges = np.clip(edges, 0, cols)
        if s.get("screen_tame_white", True):
            band = band * self._white_weights(band, edges)[..., None]
        colsum = np.concatenate([np.zeros((1, 3), np.float32), np.cumsum(band.mean(axis=0), axis=0)])
        width = np.maximum(1, edges[1:] - edges[:-1])[:, None]
        zone = (colsum[np.maximum(edges[1:], edges[:-1] + 1)] - colsum[edges[:-1]]) / width   # (n, 3)
        if self.edge in ("bottom", "top") and s.get("screen_reverse_top" if self.edge == "top"
                                                    else "screen_reverse", False):
            zone = zone[::-1]

        # HDR highlights: soft roll-off above the knee instead of hard clipping
        m = zone.max(axis=1, keepdims=True)
        knee = 0.8
        over = m > knee
        rolled = knee + (1 - knee) * (1 - np.exp(-(m - knee) / (1 - knee)))
        zone = np.where(over, zone * (rolled / np.maximum(m, 1e-6)), zone)
        zone = np.clip(zone, 0, 1)

        sat = s.get("screen_sat", 1.15)
        if abs(sat - 1) > 0.01:
            grey = zone @ np.array([0.2126, 0.7152, 0.0722], np.float32)
            zone = np.clip(grey[:, None] + (zone - grey[:, None]) * sat, 0, 1)

        # dark scenes: shadows fall away faster than the picture, so a dark film gives a dark
        # room instead of a grey glow (bright scenes are barely touched: 10 % grey keeps ~90 %)
        dark = float(s.get("screen_dark", 0.7))
        if dark > 0:
            lum = zone @ np.array([0.2126, 0.7152, 0.0722], np.float32)
            zone = zone * (lum / (lum + 0.016 * dark))[:, None]

        # smoothing (HyperHDR 'linear' style, time constant in ms)
        tau = max(0.001, s.get("screen_smooth_ms", 150) / 1000.0 / 3.0)
        calm = float(s.get("screen_calm", 0.8))
        if self.out is None or len(self.out) != n:
            self.out = self.glide = zone
        elif calm <= 0:
            self.out = self.glide = self.out + (zone - self.out) * min(1.0, dt / tau)
        else:
            # steady light, like the glow behind a TV: broad soft colours that flow instead of
            # following every pixel.
            # 1. along the strip: neighbouring LEDs blend (a wash, not a row of pixels)
            sigma = max(0.6, n / 25.0) * calm
            r = int(3 * sigma + 0.5)
            if r >= 1 and n >= 3:
                k = np.exp(-0.5 * (np.arange(-r, r + 1) / sigma) ** 2).astype(np.float32)
                k /= k.sum()
                pad = np.pad(zone, ((r, r), (0, 0)), mode="edge")
                zone = np.stack([np.convolve(pad[:, c], k, mode="valid") for c in range(3)], axis=1)
            # 2. in time: film grain, compression noise and small movements change a zone a
            # little, a cut or an explosion a lot. Small changes (relative to how bright the zone
            # is) drift in slowly; big ones move at the speed set above, a little gentler.
            change = np.abs(zone - self.out).max(axis=1)
            rel = change / (np.maximum(zone, self.out).max(axis=1) + 0.03)
            fast = self._smooth(rel, 0.06, 0.3)
            quick = tau * (1.0 + 1.5 * calm)
            slow_tau = tau * (1.0 + 10.0 * calm) + 0.25 * calm
            t_eff = slow_tau + (quick - slow_tau) * fast
            self.out = self.out + (zone - self.out) * np.minimum(1.0, dt / t_eff)[:, None]
            # 3. a second, plain glide on top: changes ease in and out instead of starting with
            # a jerk, and the steps between video frames (24-30 a second) disappear
            self.glide = self.glide + (self.out - self.glide) * min(1.0, dt / (0.10 * calm + 1e-3))
        # preview of what was sampled (sRGB-ish, downsized)
        self.band_img = np.clip(band.mean(axis=0), 0, 1) ** (1 / 2.2)
        return self.glide


class ScreenWorker(threading.Thread):
    """Background capture loop; engine reads `frame` (perceptual 0..1 for the strip)."""

    def __init__(self, engine):
        super().__init__(daemon=True)
        self.engine = engine
        self.grabber = ScreenGrabber()
        self.amb = Ambilight()
        self.running = True
        self.frame: np.ndarray | None = None
        self.frame_top: np.ndarray | None = None      # for a strip mounted above (follows the top edge)
        self.strip_frames: dict = {}                  # host -> frame: every strip, read where it hangs
        self.amb_top = Ambilight("top")
        self.amb_strip: dict = {}                     # host -> its own sampler (own length, own smoothing)
        self.lock = threading.Lock()
        self.fps = 0.0
        self.status = "idle"
        self.active = False
        self._monitor = None

    def run(self):
        last = time.perf_counter()
        frames, t0 = 0, last
        lin = None
        next_tb = 0.0
        while self.running:
            s = self.engine.s
            want = s.get("source", "music") in ("screen", "both") and AVAILABLE
            if not want:
                if self.grabber.dupl is not None:
                    self.grabber.close()
                self.active = False
                self.status = "off" if AVAILABLE else "screen capture unavailable (pip install dxcam)"
                time.sleep(0.2)
                continue
            mon = s.get("screen_monitor", "")
            if mon != self._monitor:
                self.grabber.monitor = mon
                self.grabber.close()
                self._monitor = mon
                lin = None
            try:
                # the bottom rows are always read (black bars are measured there); the top rows and
                # the full-height rows for the sides only when a strip sits at that edge
                strips = list(getattr(self.engine, "screen_strips", ()) or ())   # (host, edge, a, b, leds)
                edges = {st[1] for st in strips}
                blocks = []
                if "top" in edges:
                    blocks.append(("top", self.amb_top.rows))
                if edges & {"left", "right"}:
                    blocks.append(("side", Ambilight("left").rows))
                blocks.append(("bottom", self.amb.rows))
                got = self.grabber.grab(np.concatenate([r for _, r in blocks]), timeout_ms=15)
                if got is not None:
                    lin = got
                    layout = [(name, len(r)) for name, r in blocks]
                    frames += 1
                self.active = True
            except Exception as e:
                self.status = f"capture error: {e}"
                self.active = False
                time.sleep(0.5)
                continue
            now = time.perf_counter()
            dt, last = now - last, now
            if now >= next_tb:
                next_tb = now + 0.5
                skip = s.get("screen_taskbar", True) and self.grabber.hmonitor
                self.amb.limit = visible_bottom(self.grabber.hmonitor) if skip else 1.0
            if lin is not None:
                n = self.engine.n
                part, at = {}, 0
                for name, k in layout:
                    part[name] = lin[at:at + k]
                    at += k
                g = s.get("screen_gamma", 1.5)
                # LED drive = sRGB^g (like HyperHDR's gamma); engine applies ^2.2 afterwards
                drive = lambda lit: np.power(np.power(lit, 1 / 2.2), g / 2.2).astype(np.float32)
                out = {"bottom": drive(self.amb.process(part["bottom"], n, s, dt))}
                if "top" in part:
                    self.amb_top.bar = self.amb.bar
                    out["top"] = drive(self.amb_top.process(part["top"], n, s, dt))
                # every strip: its own stretch of its own edge, at its own length
                w, h = self.grabber.size
                per = {}
                for host, edge, a0, b0, leds in strips:
                    block = "side" if edge in ("left", "right") else edge
                    if block not in part or not leds:
                        continue
                    amb = self.amb_strip.get(host)
                    if amb is None or amb.edge != edge:
                        amb = self.amb_strip[host] = Ambilight(edge)
                    amb.bar, amb.limit = self.amb.bar, self.amb.limit
                    per[host] = drive(amb.process(part[block], int(leds), s, dt, w / max(h, 1),
                                                  part=(a0, b0), detect=False))
                for host in [k for k in self.amb_strip if k not in per]:
                    del self.amb_strip[host]
                with self.lock:
                    self.strip_frames = per
                    self.frame = out["bottom"]
                    self.frame_top = out.get("top")
            if now - t0 >= 1.0:
                self.fps = frames / (now - t0)
                frames, t0 = 0, now
            g = self.grabber
            mode = "HDR (FP16 scRGB)" if g.fmt == FMT_FP16 else ("SDR (8-bit)" if g.fmt == FMT_BGRA8 else "…")
            white = f" · SDR white {g.white:.0f} nits" if g.hdr else ""
            bar = f" · black bars {self.amb.bar:.0%}" if self.amb.bar > 0.005 else ""
            bar += " · skipping taskbar" if self.amb.limit < 0.999 else ""
            self.status = f"{g.name.split(chr(92))[-1]} {g.size[0]}×{g.size[1]} · {mode}{white} · {self.fps:.0f} fps{bar}"
            # pace to ~60 fps (AcquireNextFrame already waits for new frames)
            spare = 1 / 60 - (time.perf_counter() - now)
            if spare > 0:
                time.sleep(spare)

    def stop(self):
        self.running = False
        self.grabber.close()
