"""Render the visualizer's looks to a picture, without music or the app.

    python tools/render_vis.py                       # every look -> vis.png
    python tools/render_vis.py --looks scope,burst   # some looks
    python tools/render_vis.py --looks wall --wall all   # the light wall, a row for each of its patterns
    python tools/render_vis.py --top --genre rock    # with a truss strip, another style
    python tools/render_vis.py --check               # check picture detail and first-frame reactions

Each row is one look at four moments of a synthetic song: verse, the end of the build-up,
just after the drop, and the chorus. The song runs through the real Director and the real
shaders (tools/render_show.py makes the song). Needs a GPU with Direct3D 11; a tiny window
opens in the corner of the screen while it runs, because that is what the GPU frames hang on.
"""
from __future__ import annotations

import argparse
import math
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))
sys.path.insert(0, HERE)

from PySide6.QtCore import QSize, Qt                                           # noqa: E402
from PySide6.QtGui import (QColor, QGuiApplication, QRhi, QRhiColorAttachment, QRhiD3D11InitParams,   # noqa: E402
                           QRhiDepthStencilClearValue, QRhiReadbackDescription, QRhiReadbackResult,
                           QRhiSwapChain, QRhiTexture, QRhiTextureRenderTargetDescription, QSurface, QWindow)

from render_show import FPS, Song                                              # noqa: E402
from wled_audio.analysis import Features                                       # noqa: E402
from wled_audio.director import Director                                       # noqa: E402
from wled_audio.genre import GenreResult                                       # noqa: E402
from wled_audio.palettes import PALETTES                                       # noqa: E402
from wled_audio.theme import ThemeStore                                        # noqa: E402
from wled_audio.visualizer import LOOK_KEYS, LOOKS, WALL_KEYS, WALLS, Pipeline, VisState, WallShow   # noqa: E402

PARTS = [("verse", 2), ("build", 2), ("drop", 2), ("chorus", 4)]               # bars


class Renderer:
    def __init__(self, w: int, h: int):
        self.app = QGuiApplication.instance() or QGuiApplication([])
        win = self.win = QWindow()
        win.setSurfaceType(QSurface.SurfaceType.Direct3DSurface)
        win.setFlags(Qt.WindowType.Tool | Qt.WindowType.FramelessWindowHint | Qt.WindowType.WindowDoesNotAcceptFocus)
        g = self.app.primaryScreen().availableGeometry()
        win.setGeometry(g.right() - 40, g.bottom() - 40, 32, 32)
        win.show()
        t = time.time()
        while not win.isExposed() and time.time() - t < 5:
            self.app.processEvents()
        r = self.rhi = QRhi.create(QRhi.Implementation.D3D11, QRhiD3D11InitParams())
        if r is None:
            raise SystemExit("Direct3D 11 is not available")
        sc = self.sc = r.newSwapChain()
        sc.setWindow(win)
        sc.setFormat(QRhiSwapChain.Format.SDR)
        self.rp_sc = sc.newCompatibleRenderPassDescriptor()
        sc.setRenderPassDescriptor(self.rp_sc)
        sc.createOrResize()
        self.size = QSize(w, h)
        self.out = r.newTexture(QRhiTexture.Format.RGBA8, self.size, 1,
                                QRhiTexture.Flag.RenderTarget | QRhiTexture.Flag.UsedAsTransferSource)
        self.out.create()
        self.rt = r.newTextureRenderTarget(QRhiTextureRenderTargetDescription(QRhiColorAttachment(self.out)))
        self.rp = self.rt.newCompatibleRenderPassDescriptor()
        self.rt.setRenderPassDescriptor(self.rp)
        self.rt.create()
        self.pipe = None

    def use(self, state: VisState):
        if self.pipe is not None:
            self.p_final.destroy()
            self.pipe.release()
        self.pipe = Pipeline(self.rhi, state)
        self.pipe.ensure(self.size)
        self.p_final = self.pipe.final_pipeline(self.rp)

    def frame(self, now: float, look: int, grab: bool = False, title: float = 0.0, wall: int = 0):
        r, sc = self.rhi, self.sc
        if r.beginFrame(sc) != QRhi.FrameOpResult.FrameOpSuccess:
            raise SystemExit("the GPU did not start a frame")
        cb = sc.currentFrameCommandBuffer()
        rb, after = None, None
        if grab:
            rb = QRhiReadbackResult()
            after = r.nextResourceUpdateBatch()
            after.readBackTexture(QRhiReadbackDescription(self.out), rb)
        self.pipe.draw(cb, self.rt, self.p_final, now, 1.0 / FPS, look, title=title, after=after, wall=wall)
        cb.beginPass(sc.currentFrameRenderTarget(), QColor(0, 0, 0), QRhiDepthStencilClearValue(1.0, 0))
        cb.endPass()
        r.endFrame(sc)
        if rb is None:
            return None
        r.finish()                                   # readbacks complete once the GPU is done
        data = bytes(rb.data)
        w, h = self.size.width(), self.size.height()
        assert len(data) >= w * h * 4, "the picture did not come back from the GPU"
        return np.frombuffer(data[: w * h * 4], np.uint8).reshape(h, w, 4)[:, :, :3].copy()


def wave(t: float, f, rng) -> np.ndarray:
    """1536 samples of something like the song's audio at time t."""
    x = (t + np.arange(1536) / 48000.0)
    ph = (t % (60.0 / f.bpm)) / (60.0 / f.bpm)
    return (0.7 * f.bass * np.sin(2 * math.pi * 62 * x) * math.exp(-ph * 2.5)
            + 0.25 * f.mid * np.sin(2 * math.pi * 440 * x + 1.0)
            + 0.15 * f.treble * rng.standard_normal(1536)).astype(np.float32)


def run_look(rd: Renderer, look: str, genre: str, n: int, top: bool, bpm: float, wall: int | None = None,
             check=False) -> list:
    song = Song(bpm, PARTS)
    beat = song.beat
    marks = {"verse": 6 * beat, "build": 15.5 * beat, "drop": 16.6 * beat, "chorus": 30.3 * beat}
    grabs = {int(t * FPS): name for name, t in marks.items()}
    state = VisState()
    patterns = WallShow()
    rd.use(state)
    d = Director(n, ThemeStore(os.devnull))
    d.has_top = top
    d.new_song("render-vis " + genre, "Render Test – A Song Title")
    d.apply_learned(genre, 0.3, 0.2)
    g = GenreResult(genre=genre)
    g.source, g.updated = "learned", d.song_start + 1.0
    state.set_style(d.pal.lut)
    rng = np.random.default_rng(3)
    shots = {}
    for i in range(int(song.end * FPS)):
        t = i / FPS
        f = song.at(t)
        d.update(f, 1 / FPS, g, silent_look=False)
        img = d.render(f, 1 / FPS, dict(speed=1.0, pan=f.pan))
        now = state.t0 + t
        u8 = lambda x: (np.clip(x, 0, 1) * 255).astype(np.uint8)
        state.push(now, u8(img), u8(d.top_frame) if d.top_frame is not None else None, f, d.hit, dict(
            role=d.role, lift=d.lift, calm=d.calm or not d.profile().hits, seed=d.theme.seed,
            genre=genre, title=d.song_title, scene="Render scene", build=d.build, breath=d.breath, impact=d.impact,
            roles=d._current_palette().roles, wave=wave(t, f, rng)))
        if wall is None:
            patterns.run(state, now)
        else:
            patterns.solo(wall, state, now)
        shot = rd.frame(now, LOOK_KEYS.index(look), grab=i in grabs, title=float(not check and grabs.get(i) == "verse"),
                        wall=patterns.state(now))
        if shot is not None:
            shots[grabs[i]] = shot
    if check:
        # A GPU readback is already 8-bit. Even a failed pass can return
        # finite values, so check the picture and its response to the song.
        for part, shot in shots.items():
            if shot.max(axis=2).std() < 3 or (shot.min(axis=2) >= 250).mean() > 0.6:
                raise RuntimeError(f"{look} has too little detail or clipped highlights during {part}")
        delta = np.abs(shots["drop"].astype(np.int16) - shots["verse"]).mean()
        if delta < 3:
            raise RuntimeError(f"{look} shows almost no change from verse to drop")
    return [shots[k] for k in ("verse", "build", "drop", "chorus")]


def check_attacks(rd: Renderer, looks: list[str]):
    """Isolate an attack from camera motion, changes to the strip and the beat clock."""
    pal = PALETTES["neon"]
    x = np.linspace(0, 1, 96)
    leds = np.uint8(255 * pal(x) * (.2 + .42 * np.cos(x * 6) ** 2)[:, None])
    samples = .3 * np.sin(2 * np.pi * 90 * np.arange(1536) / 48000)
    bands = np.linspace(.56, .18, 24, dtype=np.float32)
    show = dict(music=True, role="verse", seed=372, genre="edm", wave=samples, roles=pal.roles, strobe=False)
    baseline = {}
    for event in ("", "kick", "snare", "onset"):
        state = VisState()
        state.t0 = 0.
        state.set_style(pal.lut)
        # Settle the spectrum and opening fade. Change only the last event.
        for i in range(-FPS, 1):
            t = 5. + i / FPS
            hit = event if i == 0 else ""
            f = Features(t=t, silent=False, volume=.42, bass=.41, mid=.23, treble=.22,
                         bands=bands, bands_fast=bands, beat_count=10, beat_lock=True, beat_conf=.88,
                         intensity=.43, kick=hit == "kick", kick_strength=.72 if hit == "kick" else 0.,
                         snare=hit == "snare", onset=hit == "onset", onset_strength=.8 if hit == "onset" else 0.)
            state.push(t, leds, None, f, 0., show)
        rd.use(state)
        for name in looks:
            shot = rd.frame(5.012, LOOK_KEYS.index(name), grab=True)
            step = max(1, shot.shape[0] // 270)
            pixels = shot[::step, ::step]
            if not event:
                baseline[name] = pixels.astype(np.int16)
            elif np.abs(pixels - baseline[name]).mean() < 1:
                raise RuntimeError(f"{name} barely reacts to an isolated {event} on its first frame")
    print(f"first-frame kick, snare and note checks passed for {len(looks)} looks")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--looks", default=",".join(LOOK_KEYS))
    ap.add_argument("--genre", default="edm")
    ap.add_argument("--leds", type=int, default=60)
    ap.add_argument("--bpm", type=float, default=124.0)
    ap.add_argument("--top", action="store_true", help="with a truss strip above")
    ap.add_argument("--check", action="store_true", help="test scene detail and response without the title overlay")
    ap.add_argument("--wall", default="", help="light wall patterns, a row each: all, or some of " + ",".join(WALL_KEYS))
    ap.add_argument("--size", default="480x270")
    ap.add_argument("--out", default="vis.png")
    a = ap.parse_args()
    w, h = (int(v) for v in a.size.split("x"))
    rd = Renderer(w, h)
    rows = []
    jobs = []
    for look in a.looks.split(","):
        if look == "wall" and a.wall:
            jobs += [(look, WALL_KEYS.index(k), "Wall: " + dict(WALLS)[k].lower())
                     for k in (WALL_KEYS if a.wall == "all" else a.wall.split(","))]
        else:
            jobs.append((look, None, dict(LOOKS)[look]))
    if a.check:
        check_attacks(rd, list(dict.fromkeys(look for look, _, _ in jobs)))
    for look, wall, name in jobs:
        t = time.time()
        shots = run_look(rd, look, a.genre, a.leds, a.top, a.bpm, wall, check=a.check)
        mean = [float(s.mean()) for s in shots]
        print(f"{name:20s} mean light {' '.join(f'{m:5.1f}' for m in mean)}   ({time.time() - t:.1f} s)")
        rows.append(np.concatenate(shots, axis=1))
    from PIL import Image
    Image.fromarray(np.concatenate(rows, axis=0)).save(a.out)
    print("wrote", a.out)
