"""Check charted pitches against local 48 kHz previews, without fetching or saving anything.

python -B tools/check_hook_audio.py --jobs 4
python -B tools/check_hook_audio.py --pairs 005bc3bd 0503a6ea

An audible fundamental is evidence for a note. It cannot tell us whether the
note belongs to the hook, and some notes have much stronger overtones.
"""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import sys
import zlib

import numpy as np
from scipy.fft import rfft
from scipy.signal import resample_poly

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tools.check_play_along import original
from wled_audio.hook_audio import _fingerprint
from wled_audio.fullsong import PREVIEW_WARMUP, preview_match, preview_ok
from wled_audio.game import DIFF_KEYS, build_chart
from wled_audio.learn import LearnedSong, SONG_DIR
from wled_audio.musical_timeline import Timeline
from wled_audio.nowplaying import song_identity
from wled_audio.preview import CACHE, SR


def clip_for(song):
    """Return local path, wave, clip start in song seconds and correlation."""
    artist, sep, title = song.meta["title"].partition(" \u2013 ")
    if not sep:
        return None
    # Match the preview cache key for either a player or video page title.
    choices = [(artist, title), song_identity(artist, title)[:2]]
    for artist, title in dict.fromkeys(choices):
        crc = zlib.crc32(f"{artist}|{title}".lower().encode())
        path = Path(CACHE) / f"{crc:08x}.npy"
        if not path.is_file():
            continue
        wave = np.load(path, allow_pickle=False)
        if wave.ndim != 1 or not np.isfinite(wave).all():
            raise ValueError(f"invalid preview {path.stem}")
        r, at, out = preview_match(song.env, pe=_fingerprint(wave)[0][PREVIEW_WARMUP:])
        if preview_ok(r, out):
            return path, wave, song.pos0 + at, r
    return None


def spectrum(wave):
    """Resolve actual spectral peaks in the mix, independent of both pitch trackers.

    Each frame spans 140 ms, centred every 10 ms. Use only physical peaks in
    the C2-C7 register, with no octave folding, key or harmonic model.
    """
    audio = resample_poly(wave, 1, 6)
    rate = SR // 6
    half = round(.07 * rate)
    frames = np.lib.stride_tricks.sliding_window_view(np.pad(audio, half), 2 * half)[::rate // 100]
    window = np.hanning(2 * half).astype(np.float32)
    peaks = np.zeros((len(frames), 128), np.float32)
    for i in range(0, len(frames), 128):
        mag = np.abs(rfft(frames[i:i+128] * window, 4096))
        left, top, right = mag[:, :-2], mag[:, 1:-1], mag[:, 2:]
        row, col = np.nonzero((top > left) & (top >= right) & (top > .0001 * window.sum()))
        a, b, c = left[row, col], top[row, col], right[row, col]
        hz = (col + 1 + .5 * (a-c) / ((a-b) + (c-b))) * rate / 4096
        midi = np.rint(69 + 12 * np.log2(hz / 440)).astype(int)
        ok = (midi >= 36) & (midi <= 96)
        np.maximum.at(peaks, (row[ok] + i, midi[ok]), b[ok])
    # Suppress the Hann window's sidelobes around a strong isolated note.
    peaks[peaks < peaks.max(axis=1, keepdims=True) * 10**(-30/20)] = 0
    return peaks


def evidence(peaks, times, pitch):
    """A top-five peak after the attack and its rise over the preceding sound."""
    # Require support in two of three windows to reject short transients.
    frame = np.rint(times * 100).astype(int)[:, None] + [4, 7, 10]
    strength = np.median(peaks[frame], axis=1)
    target = strength[np.arange(len(times)), pitch]
    before = np.median(peaks[frame - 15, pitch[:, None]], axis=1)
    prominent = (target > 0) & ((strength > target[:, None]).sum(axis=1) < 5)
    return prominent, prominent & (target > before * 10**(3/20))


def measure(c, peaks, start, line):
    length = (len(peaks) - 1) / 100
    mask = (c.t >= start + .25) & (c.t < start + length - .25)
    times, pitch = c.t[mask] - start, c.pitch[mask].astype(int)
    hit, rise = evidence(peaks, times, pitch)
    # Same notes at unrelated moments in the same recording.
    control = .25 + (times - .25 + 1.71) % (length - .5)
    shifted, _ = evidence(peaks, control, pitch)
    m = Counter(notes=len(times), hit=hit.sum(), rise=rise.sum(), shifted=shifted.sum())
    if line:
        for t, found in zip(c.t[mask], hit):
            voice = line.voices.at(t)
            if voice and voice.label in ("Vocal", "Instrumental"):
                m[voice.label] += 1
                m[voice.label + "_hit"] += found
    return m


def inspect(path, diff):
    song = LearnedSong(path)
    clip = clip_for(song)
    if clip is None:
        return None
    source, wave, start, r = clip
    song.timeline = Timeline.load(song)
    peaks = spectrum(wave)
    before = measure(original(song, diff), peaks, start, song.timeline)
    after = measure(build_chart(song, diff, "along"), peaks, start, song.timeline)
    return source.stem, start, r, before, after


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("ids", nargs="*", help="learned song IDs (default: entire library)")
    parser.add_argument("-d", "--difficulty", choices=DIFF_KEYS, default="normal")
    parser.add_argument("--jobs", type=int, default=1, help="parallel workers for fingerprint matching")
    parser.add_argument("--pairs", action="store_true", help="print song and preview IDs, alignment and correlation")
    args = parser.parse_args()
    paths = sorted(Path(SONG_DIR).glob("????????.npz"))
    if args.ids:
        paths = [p for p in paths if p.stem in args.ids]
        if set(args.ids) - {p.stem for p in paths}:
            parser.error("unknown song ID")
    totals = [Counter(), Counter()]
    matches, sources = 0, set()
    with ProcessPoolExecutor(max_workers=args.jobs) as pool:
        for path, pair in zip(paths, pool.map(inspect, paths, [args.difficulty] * len(paths))):
            if pair is None:
                continue
            preview, start, r, before, after = pair
            if args.pairs:
                print(path.stem, preview, f"{start:.2f}s r={r:.3f}", flush=True)
            matches += 1
            sources.add(preview)
            totals[0].update(before)
            totals[1].update(after)
    print(f"{matches}/{len(paths)} songs matched {len(sources)} local previews at {args.difficulty} difficulty")
    if not matches:
        parser.error("no aligned previews")
    for label, m in zip(("original", "current"), totals):
        def rate(key, base="notes"):
            return f"{m[key]/m[base]:.1%}" if m[base] else "n/a"

        print(f"{label} {m['notes']} targets, top-five peak {rate('hit')} "
              f"(shifted {rate('shifted')}), top-five with >3dB rise {rate('rise')}, "
              f"top-five in Vocal sections {rate('Vocal_hit', 'Vocal')}, "
              f"Instrumental {rate('Instrumental_hit', 'Instrumental')}")


if __name__ == "__main__":
    main()
