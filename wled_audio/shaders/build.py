"""Compile the visualizer shaders to .qsb (run after editing a shader):

    python -m wled_audio.shaders.build

Needs pyside6-qsb (comes with PySide6). The .qsb files hold SPIR-V, HLSL (Direct3D 11/12)
and GLSL, so the app itself never needs the shader compiler. With the Windows SDK installed
(fxc.exe) the Direct3D shaders are compiled here too, so that the app does not have to do it
every time it starts (seconds, for the light wall's patterns).
"""
from __future__ import annotations

import glob
import os
import shutil
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
SOURCES = ("fullscreen.vert", "light.frag", "composite.frag", "down.frag", "final.frag",
           "nebula_step.frag", "nebula.vert", "nebula.frag")


def qsb_tool() -> str:
    exe = shutil.which("pyside6-qsb")
    if exe:
        return exe
    cand = os.path.join(os.path.dirname(sys.executable), "Scripts", "pyside6-qsb.exe")
    if os.path.exists(cand):
        return cand
    raise SystemExit("pyside6-qsb not found")


def fxc_dir() -> str:
    """The folder of the Windows SDK's shader compiler, or '' without one."""
    exe = shutil.which("fxc")
    if exe:
        return os.path.dirname(exe)
    kits = os.path.join(os.environ.get("ProgramFiles(x86)", r"C:\Program Files (x86)"), "Windows Kits", "10", "bin")
    found = sorted(glob.glob(os.path.join(kits, "*", "x64", "fxc.exe")))
    return os.path.dirname(found[-1]) if found else ""


def expand(name: str) -> str:
    out = []
    for line in open(os.path.join(HERE, name), encoding="utf-8").read().splitlines():
        if line.strip().startswith('#include "'):
            out.append(expand(line.split('"')[1]))
        else:
            out.append(line)
    return "\n".join(out)


def main():
    tool = qsb_tool()
    fxc = fxc_dir()
    env = dict(os.environ, PATH=fxc + os.pathsep + os.environ.get("PATH", "")) if fxc else None
    if not fxc:
        print("fxc.exe not found: the app will compile the Direct3D shaders itself when it starts")
    with tempfile.TemporaryDirectory() as tmp:
        for name in SOURCES:
            src = os.path.join(tmp, name)
            with open(src, "w", encoding="utf-8") as fh:
                fh.write(expand(name))
            dst = os.path.join(HERE, name + ".qsb")
            cmd = [tool, "--glsl", "330", "--hlsl", "50", "-O"] + (["-c"] if fxc else []) + ["-o", dst, src]
            r = subprocess.run(cmd, capture_output=True, text=True, env=env)
            if r.returncode:
                print(r.stdout, r.stderr)
                raise SystemExit(f"{name}: compile failed")
            print(f"{name} -> {os.path.basename(dst)}")


if __name__ == "__main__":
    main()
