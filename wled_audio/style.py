"""Light / dark and the accent colour, for everything that is painted in Python.

The QML side has the same two values in Theme.qml; both follow Windows."""
from __future__ import annotations

from PySide6.QtCore import Qt
from PySide6.QtGui import QColor, QFont, QGuiApplication

_accent: QColor | None = None
UI_FAMILIES = ["Segoe UI Variable Text", "Segoe UI"]


def is_dark() -> bool:
    app = QGuiApplication.instance()
    if app is None:
        return True
    try:
        return app.styleHints().colorScheme() != Qt.ColorScheme.Light
    except Exception:
        return True


def system_accent() -> QColor:
    """The Windows accent colour (Settings > Personalisation > Colours)."""
    try:
        import winreg
        with winreg.OpenKey(winreg.HKEY_CURRENT_USER, r"Software\Microsoft\Windows\DWM") as k:
            v, _ = winreg.QueryValueEx(k, "AccentColor")       # 0xAABBGGRR
        return QColor(v & 0xFF, (v >> 8) & 0xFF, (v >> 16) & 0xFF)
    except Exception:
        return QColor("#0078d4")


def accent() -> QColor:
    global _accent
    if _accent is None:
        _accent = system_accent()
    return QColor(_accent)


def refresh_accent():
    global _accent
    _accent = None


def ui_font(px: float, bold: bool = False) -> QFont:
    """The body font (Segoe UI) at a pixel size, for painted text."""
    f = QFont()
    f.setFamilies(UI_FAMILIES)
    f.setPixelSize(max(1, int(round(px))))
    f.setWeight(QFont.Weight.DemiBold if bold else QFont.Weight.Normal)
    return f
