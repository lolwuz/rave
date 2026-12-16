"""Stable Windows releases from RAVE's GitHub repository."""
from __future__ import annotations

import ctypes
import json
import os
import re
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path

from . import __version__
from .downloads import download, open_https

LATEST = "https://api.github.com/repos/lolwuz/rave/releases/latest"
RELEASES = "https://github.com/lolwuz/rave/releases/download"


@dataclass(frozen=True)
class Release:
    version: str
    url: str
    size: int
    sha256: str


def newer_release(data: dict, current: str) -> Release | None:
    if data["draft"] or data["prerelease"]:
        return None
    tag = data["tag_name"]
    if not re.fullmatch(r"v?[0-9]+\.[0-9]+\.[0-9]+", tag):
        raise ValueError("Unrecognised release version")
    version = tag.removeprefix("v")
    if tuple(map(int, version.split("."))) <= tuple(map(int, current.split("."))):
        return None
    name = f"RAVE-Setup-{version}.exe"
    url = f"{RELEASES}/{tag}/{name}"
    for asset in data["assets"]:
        if asset["name"] != name or asset["browser_download_url"] != url or asset["state"] != "uploaded":
            continue
        digest = asset.get("digest") or ""
        if re.fullmatch(r"sha256:[0-9a-f]{64}", digest) and 0 < asset["size"] <= 1024**3:
            return Release(version, url, asset["size"], digest[7:])
    raise ValueError("No verifiable Windows installer in this release")


def check() -> Release | None:
    with open_https(LATEST, timeout=12) as response:
        return newer_release(json.loads(response.read(1024 * 1024)), __version__)


def installer_path() -> Path:
    return Path(os.environ["LOCALAPPDATA"]) / "RAVE" / "Updates" / "RAVE-Setup.exe"


def clean_up():
    # Windows may still have the setup file open when the updated app restarts.
    path = installer_path()
    for file in (path, path.with_suffix(".exe.part")):
        try:
            file.unlink(missing_ok=True)
        except OSError:
            pass


def fetch(release: Release, progress) -> Path:
    path = installer_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    download(release.url, path, progress, size=release.size, sha256=release.sha256)
    return path


def launch(path: Path):
    """Run setup in the same per-user location. Inno waits for this process to exit."""
    app_dir = Path(sys.executable).parent
    args = [str(path), "/SILENT", "/NORESTART", "/MERGETASKS=!openrgb",
            f"/DIR={app_dir}", f"/RAVEUPDATE={os.getpid()}"]
    # Setup is an external program. Don't pass PyInstaller's DLL search path
    # or child-process state on to it and the new copy of RAVE.
    set_dll_dir = ctypes.windll.kernel32.SetDllDirectoryW
    set_dll_dir(None)
    try:
        subprocess.Popen(args, cwd=path.parent, env={**os.environ, "PYINSTALLER_RESET_ENVIRONMENT": "1"})
    finally:
        set_dll_dir(sys._MEIPASS)
