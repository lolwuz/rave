"""Export an audio-synchronized clip through RAVE's live analyzer and GPU.

    python tools/replay_vis.py song.flac --look afterimage --start 77 --seconds 12 --out test.mp4
    python tools/replay_vis.py song.wav --look swarm --genre rock --compare-ms 250 --out timing.mp4

The comparison puts the live response on the left and a delayed copy on
the right. Both sides see exactly the same notes, camera path and colours.
Requires PyAV and Direct3D 11. No song map, capture device or LEDs needed.
"""
import argparse
import os
from collections import deque
from fractions import Fraction
from pathlib import Path

import av
import numpy as np

from render_vis import FPS, LOOK_KEYS, LOOKS, Director, GenreResult, Renderer, ThemeStore, VisState
from wled_audio.analysis import Analyzer
from wled_audio.genre import GENRES

RATE = 48000
BLOCK = RATE // FPS


def samples(path, begin, end):
    """Keep the requested range in memory. Count samples from the first audio frame."""
    parts = []
    cursor = 0
    with path.open("rb") as source, av.open(source) as stream:
        resampler = av.AudioResampler(format="fltp", layout="stereo", rate=RATE)
        frames = stream.decode(audio=0)
        while cursor < end:
            frame = next(frames, None)
            for block in resampler.resample(frame):
                last = cursor + block.samples
                if last > begin and cursor < end:
                    parts.append(block.to_ndarray()[:, max(0, begin - cursor):end - cursor])
                cursor = last
            if frame is None:
                break
    if not parts:
        raise ValueError("The clip starts after the end of the audio")
    return np.concatenate(parts, axis=1)


def render(path, out, look, genre, start, seconds, delay):
    # Give the beat tracker, camera and the feedback buffers a running start.
    skip = round(FPS * start)
    warm = min(skip, max(4 * FPS, delay))
    audio = samples(path, (skip - warm) * BLOCK, (skip + round(seconds * FPS)) * BLOCK)
    count = audio.shape[1] // BLOCK
    if count <= warm:
        raise ValueError("The requested range contains less than a frame of audio")
    mono = audio.mean(axis=0)
    analyzer = Analyzer(RATE)
    director = Director(120, ThemeStore(os.devnull))
    director.new_song(path.stem, path.stem)
    director.apply_learned(genre, 0., 0.)
    style = GenreResult(genre=genre, source="learned", updated=director.song_start + 1.)
    state = VisState()
    state.t0 = 0.
    past = deque(maxlen=delay)
    width, height = (768, 432) if delay else (1280, 720)
    renderer = Renderer(width, height)
    renderer.use(state)
    try:
        with out.open("xb") as target, av.open(target, "w", format="mp4") as movie:
            video = movie.add_stream("libx264", rate=FPS)
            video.width = width * (2 if delay else 1)
            video.height = height
            video.pix_fmt = "yuv420p"
            video.options = {"crf": "19", "preset": "veryfast"}
            sound = movie.add_stream("aac", rate=RATE)
            sound.layout = "stereo"
            sound.bit_rate = 192000
            pan = centre = 0.
            for i in range(count):
                start_sample = i * BLOCK
                end = start_sample + BLOCK
                chunk = audio[:, start_sample:end]
                analyzer.feed(mono[start_sample:end])
                f = analyzer.snapshot()
                left, right = np.sqrt(np.mean(chunk ** 2, axis=1))
                balance = (right - left) / max(.001, left + right)
                centre += (balance - centre) / (6. * FPS)
                pan += (float(np.clip((balance - centre) * 2.5, -1., 1.)) - pan) / (.08 * FPS)
                f.pan = pan
                director.update(f, 1 / FPS, style, silent_look=False)
                leds = director.render(f, 1 / FPS, dict(speed=1., pan=pan))
                palette = director._current_palette()
                wave = mono[max(0, end - 1536):end]
                now = 1. + i / FPS
                state.push(now, np.uint8(np.clip(leds * 255, 0, 255)), None, f, director.hit, dict(
                    role=director.role, genre=genre, lift=director.lift, seed=director.theme.seed,
                    calm=director.calm or not director.profile().hits, song_calm=director.calm,
                    audio_driven=True, strobe=director.strobe_ok, build=director.build, breath=director.breath,
                    impact=director.impact, roles=palette.roles, lut=palette.lut, wave=wave))
                shot = renderer.frame(now, look, grab=i >= warm - delay)
                if delay and shot is not None:
                    old = past[0] if len(past) == delay else np.zeros_like(shot)
                    past.append(shot)
                    if i >= warm:
                        shot = np.hstack((shot, old))
                if i < warm:
                    continue
                vf = av.VideoFrame.from_ndarray(shot, format="rgb24")
                vf.pts = i - warm
                for packet in video.encode(vf):
                    movie.mux(packet)
                af = av.AudioFrame.from_ndarray(np.ascontiguousarray(chunk), format="fltp", layout="stereo")
                af.sample_rate, af.time_base, af.pts = RATE, Fraction(1, RATE), (i - warm) * BLOCK
                for packet in sound.encode(af):
                    movie.mux(packet)
            for stream in (video, sound):
                for packet in stream.encode():
                    movie.mux(packet)
    finally:
        renderer.pipe.release()
    print(f"Wrote {count - warm} frames to {out}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("audio", type=Path)
    parser.add_argument("--out", type=Path, required=True, help="new MP4 file")
    parser.add_argument("--start", type=float, default=0.)
    parser.add_argument("--seconds", type=float, default=12.)
    parser.add_argument("--compare-ms", type=int, default=0, help="delay on the right, rounded to video frames")
    parser.add_argument("--look", default="afterimage")
    parser.add_argument("--genre", choices=GENRES, default="rock")
    args = parser.parse_args()
    aliases = {name.casefold(): key for key, name in LOOKS}
    aliases["moire"] = "floor"
    key = aliases.get(args.look.casefold(), args.look.casefold())
    if key not in LOOK_KEYS or key == "wall":
        parser.error("Choose a look from " + ", ".join(n for k, n in LOOKS if k != "wall"))
    if args.start < 0 or args.seconds < 1 / FPS or not 0 <= args.compare_ms <= 1000:
        parser.error("Use a nonnegative start, at least one frame and 0 to 1000 ms of delay")
    if args.out.exists():
        parser.error("Choose an unused output path")
    render(args.audio, args.out, LOOK_KEYS.index(key), args.genre, args.start, args.seconds,
           round(args.compare_ms * FPS / 1000))
