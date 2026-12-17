"""Render the visualizer's looks to a picture, without music or the app.

    python tools/render_vis.py                       # every look -> vis.png
    python tools/render_vis.py --looks phase,scatter # some looks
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

    def frame(self, now: float, look: int, grab: bool = False, title: float = 0.0, wall: int = 0, fade: float = 1.):
        r, sc = self.rhi, self.sc
        if r.beginFrame(sc) != QRhi.FrameOpResult.FrameOpSuccess:
            raise SystemExit("the GPU did not start a frame")
        cb = sc.currentFrameCommandBuffer()
        rb, after = None, None
        if grab:
            rb = QRhiReadbackResult()
            after = r.nextResourceUpdateBatch()
            after.readBackTexture(QRhiReadbackDescription(self.out), rb)
        self.pipe.draw(cb, self.rt, self.p_final, now, 1.0 / FPS, look, title=title, after=after, wall=wall, fade=fade)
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
    rng = np.random.default_rng(3)
    shots = {}
    for i in range(int(song.end * FPS)):
        t = i / FPS
        f = song.at(t)
        f.mapped_grid = f.learned   # exercise the same drum lead-ins as a synced song
        d.update(f, 1 / FPS, g, silent_look=False)
        img = d.render(f, 1 / FPS, dict(speed=1.0, pan=f.pan))
        palette = d._current_palette()
        now = state.t0 + t
        u8 = lambda x: (np.clip(x, 0, 1) * 255).astype(np.uint8)
        state.push(now, u8(img), u8(d.top_frame) if d.top_frame is not None else None, f, d.hit, dict(
            role=d.role, lift=d.lift, calm=d.calm or not d.profile().hits, song_calm=d.calm, seed=d.theme.seed,
            genre=genre, title=d.song_title, scene="Render scene", build=d.build, breath=d.breath, impact=d.impact,
            roles=palette.roles, lut=palette.lut, wave=wave(t, f, rng)))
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


def check_frequency_detail(rd: Renderer, looks: list[str]):
    """Move notes within each register, preserving volume, drum and attack cues.

    A global flash or zoom would give identical pictures. Measure how much
    of the image actually changes when different frequency bands sound.
    """
    pal = PALETTES["neon"]
    leds = np.full((60, 3), 92, np.uint8)
    show = dict(role="chorus", seed=772, roles=pal.roles)
    reference = {}
    abstract = [key for key in looks if key != "wall"]
    if not abstract:
        return
    for take, active in enumerate(([1, 2, 8, 9, 17, 18], [4, 5, 13, 14, 21, 22])):
        st = VisState()
        st.t0 = 0.
        st.set_style(pal.lut)
        bands = np.full(24, .12, np.float32)
        for i in range(60):
            if i == 51:
                bands[active] = .94
            f = Features(silent=False, volume=.42, bass=.41, mid=.23, treble=.22,
                         bands=bands, bands_fast=bands, kick=i == 51, kick_strength=.8, snare=i == 51)
            st.push(1. + i / FPS, leds, None, f, 0., show)
        rd.use(st)
        for key in abstract:
            look = LOOK_KEYS.index(key)
            for _ in range(4):
                rd.frame(2., look)
            shot = rd.frame(2., look, grab=True)
            if not take:
                reference[key] = shot.astype(np.int16)
                continue
            diff = np.abs(shot - reference[key]).max(axis=2)
            changed = (diff > 8).mean()
            print(f"{dict(LOOKS)[key]:20} frequency response {changed:.1%} of picture")
            if changed < .01:
                raise RuntimeError(f"{key} lost its response to individual frequencies")


def check_melody(rd: Renderer, looks: list[str]):
    """Transpose a sustained note with all camera, timing and drum cues frozen."""
    pal = PALETTES["neon"]
    leds = np.full((60, 3), 101, np.uint8)
    bands = np.linspace(.59, .25, 24, dtype=np.float32)
    reference = {}
    for pitch in (59, 79):
        state = VisState()
        state.t0 = 0.
        state.set_style(pal.lut)
        f = Features(silent=False, volume=.42, bass=.41, mid=.42, treble=.22,
                     lead_note=pitch, lead_conf=.87, bands=bands, bands_fast=bands)
        for i in range(96):
            state.push(1. + i / FPS, leds, None, f, 0., dict(role="verse", seed=201, roles=pal.roles))
        # A change in the shared camera bank alone should never pass.
        state.score.bank = 0.
        rd.use(state)
        for key in looks:
            look = LOOK_KEYS.index(key)
            for _ in range(8):
                rd.frame(state.fed, look)
            shot = rd.frame(state.fed, look, grab=True)
            if key not in reference:
                reference[key] = shot.astype(np.int16)
                continue
            diff = np.abs(shot - reference[key]).max(axis=2)
            changed = (diff > 8).mean()
            print(f"{dict(LOOKS)[key]:20} lead response {changed:.1%} of picture")
            if key == "wall":
                if diff.max() > 1:
                    raise RuntimeError("lead tracking changed the light wall")
            elif changed < .005:
                raise RuntimeError(f"{key} lost its response to the lead note")


def check_palette(rd: Renderer, looks: list[str]):
    """Keep the geometry and timing identical. Only change the song colours.

    On lit, chromatic surfaces Fire should be warmer than blue, Ocean
    cooler than red. Also check a neutral show for embedded colour wheels,
    channel swaps and fixed tints. Leave room for neutral specular light.
    """
    from wled_audio.palettes import Palette

    schemes = (PALETTES["fire"], PALETTES["ocean"], Palette("silver", ["#222222", "#eeeeee"]))
    x = np.linspace(0, 1, 96)
    for scheme in schemes:
        leds = np.uint8(255 * scheme(x) * (.43 + .4 * np.cos(x * 6) ** 2)[:, None])
        state = VisState()
        state.t0 = 0.
        show = dict(role="chorus", seed=711, genre="rock", lut=scheme.lut, roles=scheme.roles)
        for i in range(110):
            bands = (.45 + .23 * np.sin(np.arange(24) * .95 + i * .09)).astype(np.float32)
            f = Features(silent=False, level_db=-20., volume=.54, bass=.58, mid=.46, treble=.38,
                         lead_note=65, lead_conf=.78, bands=bands, bands_fast=bands,
                         beat_count=i // 30, beat_phase=i % 30 / 30, beat_lock=True, beat_conf=.9,
                         kick=i % 30 == 15, kick_strength=.74, snare=i == 88, beat=i % 30 == 0, intensity=.55)
            state.push(1 + i / FPS, leds, None, f, 0., show)
        rd.use(state)
        for key in looks:
            look = LOOK_KEYS.index(key)
            for _ in range(20):
                rd.frame(state.fed, look)
            rgb = rd.frame(state.fed, look, grab=True).astype(np.int16)
            lit = rgb.max(axis=2) > 54
            spread = np.ptp(rgb, axis=2)
            if not lit.any():
                raise RuntimeError(f"{key} lost the lit parts of {scheme.name}")
            if scheme.name == "silver":
                if np.percentile(spread[lit], 95) > 10:
                    raise RuntimeError(f"{key} added its own colours to a neutral song")
            else:
                colour = lit & (spread > 18)
                red = rgb[:, :, 0] - rgb[:, :, 2]
                matched = red > 0 if scheme.name == "fire" else red < 0
                if colour.mean() < .015 or matched[colour].mean() < .86:
                    raise RuntimeError(f"{key} lost the {scheme.name} palette")
    print(f"Fire, Ocean and monochrome checks passed for {len(looks)} looks")


def check_travel(rd: Renderer, looks: list[str]):
    """Freeze time, spectrum, hit envelopes and palettes. Move only the camera."""
    st = VisState()
    st.t0 = 0.
    pal = PALETTES["neon"]
    st.set_style(pal.lut)
    leds = np.full((60, 3), 110, np.uint8)
    for i in range(90):
        bands = (.46 + .25 * np.sin(.79 * np.arange(24) + .11 * i)).astype(np.float32)
        f = Features(silent=False, volume=.53, bass=.5, mid=.42, treble=.31,
                     bands=bands, bands_fast=bands, kick=i % 30 == 26, snare=i == 83)
        st.push(1. + i / FPS, leds, None, f, 0., dict(role="chorus", seed=673, roles=pal.roles))
    rd.use(st)
    for key in looks:
        look = LOOK_KEYS.index(key)
        shots = []
        for distance in (.17, 1.53):
            st.motion_id += 1
            st.camera.distance = st.camera.backing_distance = st.camera.rest_distance = distance
            for _ in range(5):
                rd.frame(st.fed, look)
            shots.append(rd.frame(st.fed, look, grab=True).astype(np.int16))
        diff = np.abs(shots[1] - shots[0]).max(axis=2)
        if key == "wall":
            if diff.max() > 1:
                raise RuntimeError("the camera moved the light wall")
        elif (diff > 8).mean() < .01:
            raise RuntimeError(f"{key} lost its response to camera position")
    print(f"camera movement checks passed for {len(looks)} looks")


def check_groove(rd: Renderer, looks: list[str]):
    """Keep the strip, camera, spectrum and latest hit fixed across each comparison."""
    # Swarm sweeps in bar time, independent of the individual beat.
    clocked = [key for key in looks if key != "nebula"]
    if not clocked:
        return
    st = VisState()
    st.t0 = 0.
    pal = PALETTES["neon"]
    st.set_style(pal.lut)
    leds = np.full((60, 3), 98, np.uint8)
    bands = np.linspace(.59, .25, 24, dtype=np.float32)
    for i in range(FPS + 1):
        f = Features(silent=False, volume=.53, bass=.5, mid=.42, treble=.31, intensity=.65,
                     bands=bands, bands_fast=bands, kick=i == FPS, kick_strength=.8,
                     bpm=120., beat_lock=True, beat_conf=1.)
        st.push(1. + i / FPS, leds, None, f, 0., dict(role="chorus", seed=673, roles=pal.roles))
    rd.use(st)

    def shot(key):
        st.motion_id += 1  # restart feedback from the same empty buffer
        look = LOOK_KEYS.index(key)
        for _ in range(4):
            rd.frame(st.fed, look)
        return rd.frame(st.fed, look, grab=True).astype(np.int16)

    def changed(a, b):
        return (np.abs(a - b).max(axis=2) > 8).mean()

    for key in clocked:
        for locked in (0., 1.):
            st.groove = locked
            poses = []
            for phase in (.32, .98):
                st.phase = phase
                st._bar_pos = st._beats + phase  # isolate the beat from slower bar sweeps
                poses.append(shot(key))
            delta = changed(*poses)
            if locked and delta < .025:
                raise RuntimeError(f"{key} lost its beat movement ({delta:.1%} changed)")
            if not locked and delta > .001:
                raise RuntimeError(f"{key} still follows an unlocked beat")
        # A build and the return of the bass should read differently
        # even at the same volume, palette and point in the beat.
        st.phase = .32
        st._bar_pos = st._beats + st.phase
        st.build = st.score.anticipation = .9
        build = shot(key)
        st.build = st.score.anticipation = 0.
        st.score.returning = .8
        release = changed(build, shot(key))
        st.score.returning = 0.
        if release < .025:
            raise RuntimeError(f"{key} lost the transition out of a build ({release:.1%} changed)")
        print(f"{dict(LOOKS)[key]:20} beat movement {delta:.1%}, build to return {release:.1%} of picture")

        if key not in ("wall", "tunnel", "ferrofluid"):
            # Change only the backing, holding camera position, palette,
            # current note, drums and exposure cues fixed. Remove global
            # brightness and contrast so fading alone cannot pass.
            images = []
            saved = st.score.backing
            for amount in (0., 1.):
                st.score.backing = amount
                gray = shot(key).mean(axis=2)
                images.append((gray - gray.mean()) / max(1., gray.std()))
            st.score.backing = saved
            shape = np.abs(images[1] - images[0]).mean()
            if shape < .035:
                raise RuntimeError(f"{key} lost its change of shape on a break ({shape:.3f})")

    # Isolate short breaks from the slower change of backing. Leave
    # the camera and the rest of the arrangement completely still.
    for key in ("horizon", "curtain"):
        if key in clocked:
            playing = shot(key)
            st.score.rest = 1.
            stopped = shot(key)
            st.score.rest = 0.
            if changed(playing, stopped) < .05:
                raise RuntimeError(f"{key} lost its response to a short break")

    if "afterimage" in clocked:
        # With no drum events, the ink should open once and gather
        # again before the next count. Measure the vertical spread of
        # light around its own centre, independent of overall exposure.
        st.kick_t = st.kick_ts[0] = -1e9
        widths = []
        for phase in (0., .22, .62, .99):
            st.phase = phase
            st._bar_pos = st._beats + phase
            profile = shot("afterimage").mean(axis=(1, 2))
            y = np.arange(len(profile))
            centre = np.average(y, weights=profile)
            widths.append(np.sqrt(np.average((y - centre) ** 2, weights=profile)))
        start, opened, gathering, end = widths
        if not (opened > gathering > end and opened > 1.1 * start and abs(end - start) < .05 * start):
            raise RuntimeError(f"Afterimage lost the continuous pulse {widths}")
        st.phase = .32
        st._bar_pos = st._beats + st.phase

        # Compare the shapes 33 ms into each stroke with identical
        # light envelopes and empty feedback. Ignore global brightness.
        contours = []
        for kick, snare in ((False, False), (True, False), (False, True)):
            st.kick_t = st.kick_ts[0] = st.fed - .033 if kick else -1e9
            st.snare_t = st.snare_ts[0] = st.fed - .033 if snare else -1e9
            gray = shot("afterimage").mean(axis=2)
            contours.append((gray - gray.mean()) / max(1., gray.std()))
        st.kick_t = st.kick_ts[0] = st.fed
        st.snare_t = st.snare_ts[0] = -1e9
        for a, b in ((0, 1), (0, 2), (1, 2)):
            if np.abs(contours[a] - contours[b]).mean() < .08:
                raise RuntimeError("Afterimage lost the distinct kick and snare shapes")

    for key in ("ferrofluid", "stage"):
        if key not in clocked:
            continue
        # A double kick must keep the previous wave. A beat at 90 BPM
        # should carry it as far across the lake as a beat at 150 BPM.
        st.bpm = 120.
        st.kick_ts[1] = -1e9
        single = shot(key)
        st.kick_bass[1] = .8
        pairs = []
        for bpm in (90., 150.):
            st.bpm = bpm
            st.kick_ts[1] = st.fed - 60. / bpm
            pairs.append(shot(key))
        delta = changed(single, pairs[0])
        if delta < .01 or changed(*pairs) > .005:
            raise RuntimeError(f"{key} lost a kick or its waves drifted with tempo")
        if key == "ferrofluid":
            # Keep both kick times fixed. A weak earlier hit should
            # leave a smaller crest even if the latest kick was loud.
            st.kick_bass[1] = .1
            weak = shot(key)
            if np.abs(weak - single).mean() > .5 * np.abs(pairs[1] - single).mean():
                raise RuntimeError("Mercury lost the strength of the previous kick")
        print(f"{dict(LOOKS)[key]:20} previous kick {delta:.1%} of picture")


def check_history(rd: Renderer, looks: list[str]):
    """Freeze the clock and the audio. Only persistent GPU state should move."""
    for key in ("liquid", "hive", "afterimage", "nebula", "ferrofluid"):
        if key not in looks:
            continue
        st = VisState()
        st.t0 = 0.
        pal = PALETTES["neon"]
        st.set_style(pal.lut)
        st.push(1., np.full((60, 3), 110, np.uint8), None,
                Features(silent=False, kick=True, kick_strength=.8, snare=True), 0.,
                dict(role="chorus", seed=41, roles=pal.roles))
        rd.use(st)
        look = LOOK_KEYS.index(key)
        first = rd.frame(1., look, grab=True)
        for _ in range(10):
            rd.frame(1., look)
        later = rd.frame(1., look, grab=True)
        if np.abs(first.astype(float) - later).mean() < .2:
            raise RuntimeError(f"{key} lost its history")
        # A seek resets the feedback texture or the particle simulation.
        st.motion_id += 1
        again = rd.frame(1., look, grab=True)
        if np.abs(first.astype(float) - again).mean() > .1:
            raise RuntimeError(f"{key} retained old motion across a seek")
        for other in (LOOK_KEYS.index("scope"), look):
            for fade in (0., .5, 1.):
                shot = rd.frame(1., other, grab=True, fade=fade)
                if shot.std() < 3.:
                    raise RuntimeError(f"{key} went blank during a dissolve")
        print(f"{key} history, reset and dissolve checks passed")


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
    aliases = {name.casefold(): key for key, name in LOOKS}
    aliases.update(moire="floor")
    requested = [name.strip().casefold() for name in a.looks.split(",")]
    looks = [aliases.get(name, name) for name in requested]
    for look in looks:
        if look not in LOOK_KEYS:
            ap.error(f"unknown look {look!r}, choose from " + ", ".join(name for _, name in LOOKS))
    w, h = (int(v) for v in a.size.split("x"))
    rd = Renderer(w, h)
    rows = []
    jobs = []
    for look in looks:
        if look == "wall" and a.wall:
            jobs += [(look, WALL_KEYS.index(k), "Wall: " + dict(WALLS)[k].lower())
                     for k in (WALL_KEYS if a.wall == "all" else a.wall.split(","))]
        else:
            jobs.append((look, None, dict(LOOKS)[look]))
    if a.check:
        looks = list(dict.fromkeys(look for look, _, _ in jobs))
        check_attacks(rd, looks)
        check_frequency_detail(rd, looks)
        check_melody(rd, looks)
        check_palette(rd, looks)
        check_travel(rd, looks)
        check_groove(rd, looks)
        check_history(rd, looks)
    for look, wall, name in jobs:
        t = time.time()
        shots = run_look(rd, look, a.genre, a.leds, a.top, a.bpm, wall, check=a.check)
        mean = [float(s.mean()) for s in shots]
        print(f"{name:20s} mean light {' '.join(f'{m:5.1f}' for m in mean)}   ({time.time() - t:.1f} s)")
        rows.append(np.concatenate(shots, axis=1))
    from PIL import Image
    Image.fromarray(np.concatenate(rows, axis=0)).save(a.out)
    print("wrote", a.out)
