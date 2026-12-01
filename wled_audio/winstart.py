"""Start RAVE with Windows (per user, no admin): a value under
HKCU\\Software\\Microsoft\\Windows\\CurrentVersion\\Run that launches RAVE.pyw with
pythonw (no console window) and --tray, so it starts quietly in the system tray."""
from __future__ import annotations

import os
import sys

RUN_KEY = r"Software\Microsoft\Windows\CurrentVersion\Run"
NAME = "RAVE"
LAUNCHER = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "RAVE.pyw")


def _pythonw() -> str:
    exe = sys.executable
    cand = os.path.join(os.path.dirname(exe), "pythonw.exe")
    return cand if os.path.exists(cand) else exe


def command() -> str:
    if getattr(sys, "frozen", False):          # installed RAVE.exe
        return f'"{sys.executable}" --tray'
    return f'"{_pythonw()}" "{LAUNCHER}" --tray'


def is_enabled() -> bool:
    try:
        import winreg
        with winreg.OpenKey(winreg.HKEY_CURRENT_USER, RUN_KEY) as k:
            val, _ = winreg.QueryValueEx(k, NAME)
            return bool(val)
    except OSError:
        return False


def set_enabled(on: bool) -> bool:
    """Add or remove the startup entry. Returns True when it worked."""
    try:
        import winreg
        with winreg.OpenKey(winreg.HKEY_CURRENT_USER, RUN_KEY, 0, winreg.KEY_SET_VALUE) as k:
            if on:
                winreg.SetValueEx(k, NAME, 0, winreg.REG_SZ, command())
            else:
                try:
                    winreg.DeleteValue(k, NAME)
                except FileNotFoundError:
                    pass
        return True
    except OSError:
        return False
