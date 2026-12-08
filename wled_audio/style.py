"""The Stage look's colours, for everything that is painted in Python.

RAVE is always dark (a stage at night): the window is near-black and colour comes only from
the light. The accent follows the song: the bridge sets it from the current palette, so
buttons, sliders and the lit dots carry the colour of the show. Theme.qml has the same values."""
from __future__ import annotations

from PySide6.QtGui import QColor, QFont

STAGE_ACCENT = "#ff4f9a"            # before the first song, and for palettes without a clear colour
_accent = QColor(STAGE_ACCENT)
UI_FAMILIES = ["Segoe UI Variable Text", "Segoe UI"]


def is_dark() -> bool:
    return True


def accent() -> QColor:
    return QColor(_accent)


def set_accent(colour: QColor):
    global _accent
    _accent = QColor(colour)


def accent_from_lut(lut) -> QColor:
    """The palette's clearest colour, brought to one brightness so text on it stays readable.
    A palette without a clear colour (white, greys) gives the stage pink."""
    best, score = None, 0.0
    for c in lut[::8]:
        q = QColor.fromRgbF(float(c[0]), float(c[1]), float(c[2]))
        s = q.hsvSaturationF() * q.valueF()
        if s > score:
            best, score = q, s
    if best is None or best.hsvSaturationF() < 0.3:
        return QColor(STAGE_ACCENT)
    h = max(0.0, best.hslHueF())
    return QColor.fromHslF(h, max(0.75, best.hslSaturationF()), 0.62)


def text_scale() -> float:
    """Windows' text size (Settings > Accessibility > Text size), 1.0 to 2.25."""
    try:
        import winreg
        with winreg.OpenKey(winreg.HKEY_CURRENT_USER, r"Software\Microsoft\Accessibility") as k:
            v, _ = winreg.QueryValueEx(k, "TextScaleFactor")
        return max(1.0, min(2.25, int(v) / 100))
    except Exception:
        return 1.0


def ui_font(px: float, bold: bool = False) -> QFont:
    """The body font (Segoe UI) at a pixel size, for painted text."""
    f = QFont()
    f.setFamilies(UI_FAMILIES)
    f.setPixelSize(max(1, int(round(px))))
    f.setWeight(QFont.Weight.DemiBold if bold else QFont.Weight.Normal)
    return f
