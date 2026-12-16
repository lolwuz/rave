"""Render a light show without audio or LEDs, to look at it and to check it.

    python tools/render_show.py                 # a whole synthetic song -> show.png
    python tools/render_show.py --effects       # every effect, 8 s each -> effects.png
    python tools/render_show.py --check         # run everything and check the frames (no image)

The picture is the strip over time: time runs left to right, the LEDs top to bottom.
A synthetic song (kick on every beat, snare on 2 and 4, eighth-note hi-hats) is played
through the real Director as a learned song: intro, verse, chorus, verse, chorus,
breakdown, build-up, drop, last chorus.
"""
from __future__ import annotations

import argparse
import math
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

from wled_audio.analysis import NB, Features          # noqa: E402
from wled_audio.director import Director              # noqa: E402
from wled_audio.effects import EFFECTS                # noqa: E402
from wled_audio.genre import GenreResult              # noqa: E402
from wled_audio.palettes import PALETTES              # noqa: E402
from wled_audio.theme import ThemeStore               # noqa: E402

FPS = 60
SONG = [("intro", 4), ("verse", 8), ("chorus", 8), ("verse", 8), ("chorus", 8), ("breakdown", 4),
        ("build", 4), ("drop", 8), ("chorus", 8)]                      # (part, bars)
LOUD = {"intro": 0.35, "verse": 0.55, "chorus": 0.85, "breakdown": 0.3, "build": 0.6, "drop": 1.0}


class Song:
    """Features of a synthetic song, frame by frame."""

    def __init__(self, bpm: float = 124.0, parts=SONG, learned: bool = True):
        self.bpm, self.learned = bpm, learned
        self.beat = 60.0 / bpm
        self.parts, t = [], 0.0
        for role, bars in parts:
            self.parts.append((t, t + bars * 4 * self.beat, role))
            t += bars * 4 * self.beat
        self.end = t
        self.peaks = []
        for a, b, r in self.parts:
            if r in ("chorus", "drop"):
                if self.peaks and a - self.peaks[-1][1] < 0.5:
                    self.peaks[-1][1] = b
                else:
                    self.peaks.append([a, b])
        self.rng = np.random.default_rng(1)
        self.prev = -1.0

    def at(self, t: float) -> Features:
        tp, self.prev = self.prev, t
        role, start = next(((r, a) for a, b, r in self.parts if a <= t < b), ("verse", 0.0))
        loud = LOUD[role]
        pos = t / self.beat

        def crossed(step, offset=0.0):                 # did a grid line pass since the last frame?
            return math.floor((t / self.beat - offset) / step) != math.floor((tp / self.beat - offset) / step)

        def until(step, offset=0.0):
            x = (pos - offset) / step
            return (math.ceil(x + 1e-9) - x) * step * self.beat

        drums = role not in ("intro", "breakdown")
        beat = crossed(1.0)
        bi = int(pos)
        kick = beat and (drums or role == "build")
        snare = drums and crossed(2.0, 1.0)
        hihat = role != "breakdown" and crossed(0.5)
        ph = pos - bi
        env = math.exp(-ph * 4)
        bands = np.clip(self.rng.random(NB).astype(np.float32) * 0.25 + loud * 0.5, 0, 1)
        bands[:4] = np.clip(loud * (0.35 + 0.65 * env), 0, 1) if drums else 0.15
        drops = [a for a, b, r in self.parts if r == "drop"]
        nxt = [d for d in drops if d > t]
        f = Features(
            t=t, silent=False, volume=loud * (0.75 + 0.25 * env), bands=bands, bands_fast=bands,
            bass=float(bands[:4].mean()), mid=float(bands[8:16].mean()), treble=float(bands[18:].mean()),
            onset=kick or snare or hihat, kick=kick, snare=snare, hihat=hihat, beat=beat,
            drop=any(tp < d <= t for d in drops), kick_strength=0.9 if kick else 0.0,
            onset_strength=0.8 if (kick or snare) else 0.0, bpm=self.bpm, beat_conf=1.0, beat_phase=ph,
            beat_count=bi, downbeat=beat and bi % 4 == 0, bar_beat=bi % 4, phrase_bar=(bi // 4) % 8,
            intensity=0.3 + 0.7 * loud, section={"drop": "drop", "breakdown": "breakdown", "build": "build"}.get(role, "normal"),
            section_age=t - start, part="chorus" if role == "chorus" else "verse", part_age=t - start, song_age=t,
            pan=0.6 * math.sin(t * 0.7),
        )
        chroma = np.zeros(12, np.float32)
        chroma[[0, 4, 7] if (bi // 8) % 2 == 0 else [5, 9, 0]] = (1.0, 0.7, 0.8)
        f.chroma = chroma
        if self.learned:
            f.learned, f.role = True, role
            for j, (a, b, _) in enumerate(self.parts):
                if a <= t < b:
                    f.part_left, f.part_len = b - t, b - a
                    if j + 1 < len(self.parts):
                        x, y, f.next_role = self.parts[j + 1]
                        f.next_len = y - x
                    break
            f.drop_in = nxt[0] - t if nxt else -1.0
            f.kick_in = until(1.0) if drums else -1.0
            f.snare_in = until(2.0, 1.0) if drums else -1.0
            f.part_of = len(self.peaks)
            f.part_n = next((i + 1 for i, (a, b) in enumerate(self.peaks) if a <= t < b), 0)
        return f


def check(frame: np.ndarray, n: int, what: str, top: float = 1.0001):
    assert frame.shape == (n, 3), f"{what}: shape {frame.shape}"
    assert np.isfinite(frame).all(), f"{what}: not finite"
    assert frame.min() >= -1e-4 and frame.max() <= top, f"{what}: range {frame.min():.3f}..{frame.max():.3f}"


def save(path: str, cols: list, n: int, marks=()):
    from PIL import Image
    img = np.clip(np.stack(cols, axis=1), 0, 1)                    # (n, frames, 3), perceptual
    img = np.repeat((img * 255).astype(np.uint8), max(1, 240 // n), axis=0)
    for x in marks:                                                # part boundaries
        if 0 <= x < img.shape[1]:
            img[:6, x] = 255
    Image.fromarray(img).save(path)
    print("wrote", path, img.shape[1], "x", img.shape[0])


def run_show(n: int, genre: str, out: str | None, bpm: float, learned: bool, layers: bool = True):
    song = Song(bpm, learned=learned)
    d = Director(n, ThemeStore(os.devnull))
    d.layers = layers
    d.has_back = True
    d.new_song("render-test " + genre, "Render test")
    g = GenreResult(genre=genre)
    g.source, g.updated, g.energy, g.valence = "learned", d.song_start + 1.0, 0.3, 0.2
    d.apply_learned(genre, 0.3, 0.2)
    cols, levels, seen = [], {}, []
    for i in range(int(song.end * FPS)):
        f = song.at(i / FPS)
        d.update(f, 1 / FPS, g, silent_look=False)
        frame = d.render(f, 1 / FPS, dict(speed=1.0, pan=f.pan))
        check(frame, n, f"show {genre} t={i / FPS:.2f} {d.cur_name}")
        check(d.back_frame, n, "backlight")
        if not seen or seen[-1][1:] != (d.role, d.cur_name, d.lift):
            seen.append((i / FPS, d.role, d.cur_name, d.lift))
        levels.setdefault((d.role, d.lift), []).append(float(frame.max(axis=1).mean()))
        if i % 3 == 0:
            cols.append(frame)
    print(f"{genre}: palette {d.pal_name}, theme {d.theme.roles}")
    for t, role, cue, lift in seen:
        print(f"  {t:6.1f}s  {role:9s} lift {lift}  {cue}")
    for (role, lift), v in levels.items():
        print(f"  mean light  {role:9s} lift {lift}: {np.mean(v):.3f}")
    if out:
        save(out, cols, n, [int(a * FPS / 3) for a, b, r in song.parts])
    return seen


def run_effects(n: int, out: str | None, bpms=(124.0,), palette: str = "neon"):
    cols, marks = [], []
    for bpm in bpms:
        for name, cls in EFFECTS.items():
            song = Song(bpm, [("verse", 2), ("build", 2), ("drop", 2), ("chorus", 2)])
            e = cls(n)
            marks.append(len(cols))
            for i in range(int(min(song.end, 8.0) * FPS)):
                f = song.at(i / FPS)
                frame = np.asarray(e.render(f, 1 / FPS, PALETTES[palette], dict(shift=0.0, speed=1.0, rot=0, pan=f.pan)))
                check(frame, n, f"effect {name} @ {bpm:.0f} BPM t={i / FPS:.2f}", top=3.0)   # the director clips
                if i % 3 == 0 and bpm == bpms[0]:
                    cols.append(frame)
    print(f"{len(EFFECTS)} effects ok at {', '.join(f'{b:.0f}' for b in bpms)} BPM")
    if out:
        save(out, cols, n, marks)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--leds", type=int, default=60)
    ap.add_argument("--genre", default="edm")
    ap.add_argument("--bpm", type=float, default=124.0)
    ap.add_argument("--live", action="store_true", help="play it as a song RAVE has not learned")
    ap.add_argument("--effects", action="store_true")
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--out", default="")
    a = ap.parse_args()
    if a.check:
        run_effects(a.leds, None, bpms=(70.0, 124.0, 176.0))
        run_effects(17, None)
        for genre in ("edm", "rock", "pop", "chill", "metal", "jazz", "hiphop", "latin", "acoustic", "classical"):
            run_show(a.leds, genre, None, a.bpm, learned=True)
        run_show(a.leds, "edm", None, 150.0, learned=False)
        print("all checks passed")
    elif a.effects:
        run_effects(a.leds, a.out or "effects.png")
    else:
        run_show(a.leds, a.genre, a.out or "show.png", a.bpm, learned=not a.live)
