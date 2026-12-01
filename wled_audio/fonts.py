"""App fonts. Segoe UI Variable (Windows' own, via Fluent) stays the body font so
menus and settings feel native; two bundled fonts add character where you look first:

  * Space Grotesk: headings (genre, BPM, effect name, page titles)
  * Geist Mono:    live numbers (times, percentages, levels); fixed-width digits
                   keep changing values from jittering sideways

Both are variable fonts under the SIL Open Font License (see fonts/OFL-*.txt).
If they cannot be loaded, Qt falls back to Segoe UI, so nothing breaks."""
from __future__ import annotations

import os

from PySide6.QtGui import QFont, QFontDatabase

FONT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "fonts")
HEAD = "Space Grotesk"
NUM = "Geist Mono"
_FALLBACK = ["Segoe UI Variable Display", "Segoe UI"]
_loaded = False


def load_fonts():
    """Register the bundled fonts with Qt (once, after the QApplication exists)."""
    global _loaded
    if _loaded:
        return
    _loaded = True
    try:
        for name in os.listdir(FONT_DIR):
            if name.lower().endswith((".ttf", ".otf")):
                QFontDatabase.addApplicationFont(os.path.join(FONT_DIR, name))
    except OSError:
        pass


def _restyle(widget, family: str, weight=None, spacing: float = 100.0):
    load_fonts()
    f = QFont(widget.font())
    f.setFamilies([family] + _FALLBACK)
    if weight is not None:
        f.setWeight(weight)
    f.setLetterSpacing(QFont.PercentageSpacing, spacing)
    widget.setFont(f)
    return widget


def heading(widget, weight=QFont.Medium):
    """Space Grotesk at the widget's current size (slightly tightened)."""
    return _restyle(widget, HEAD, weight, 99.0)


def numbers(widget):
    """Geist Mono at the widget's current size."""
    return _restyle(widget, NUM)


def num_font(point_size: float) -> QFont:
    """A Geist Mono QFont for painted numbers (axes, readouts)."""
    load_fonts()
    f = QFont()
    f.setFamilies([NUM] + _FALLBACK)
    f.setPointSizeF(point_size)
    return f
