"""Writes RAVE.ico (all sizes Windows uses, PNG-compressed) from the app icon that
wled_audio/icons.py paints, for shortcuts (Start menu, desktop) that need an icon
file, plus docs/icon.png for the README. Run again after changing the icon:
    python tools/make_icon.py"""
from __future__ import annotations

import os
import struct
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from PySide6.QtCore import QBuffer, QByteArray, QIODevice, Qt  # noqa: E402
from PySide6.QtGui import QGuiApplication, QImage, QPainter  # noqa: E402

from wled_audio.icons import paint_app_icon  # noqa: E402

SIZES = (16, 20, 24, 32, 40, 48, 64, 128, 256)
OUT = os.path.join(ROOT, "wled_audio", "RAVE.ico")
README_PNG = os.path.join(ROOT, "docs", "icon.png")


def png_bytes(size: int) -> bytes:
    img = QImage(size, size, QImage.Format_ARGB32_Premultiplied)
    img.fill(Qt.transparent)
    p = QPainter(img)
    paint_app_icon(p, size)
    p.end()
    data = QByteArray()
    buf = QBuffer(data)
    buf.open(QIODevice.WriteOnly)
    img.save(buf, "PNG")
    return bytes(data)


def main():
    app = QGuiApplication.instance() or QGuiApplication(sys.argv)  # noqa: F841 (needed for painting)
    images = [(s, png_bytes(s)) for s in SIZES]
    header = struct.pack("<HHH", 0, 1, len(images))
    offset = 6 + 16 * len(images)
    entries, blobs = b"", b""
    for s, png in images:
        dim = 0 if s >= 256 else s                     # 0 means 256 in the ICO directory
        entries += struct.pack("<BBBBHHII", dim, dim, 0, 0, 1, 32, len(png), offset)
        blobs += png
        offset += len(png)
    with open(OUT, "wb") as fh:
        fh.write(header + entries + blobs)
    with open(README_PNG, "wb") as fh:
        fh.write(dict(images)[256])
    print(f"wrote {OUT} ({len(images)} sizes) and {README_PNG}")


if __name__ == "__main__":
    main()
