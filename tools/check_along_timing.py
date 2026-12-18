"""Read-only Play Along attack timing vs fingerprint-aligned local previews.

python -B tools/check_along_timing.py --contains "Adult DVD" --per-song
python -B tools/check_along_timing.py --leads-only 253ac675 423776a2

Positive offsets mean late chart notes. Peaks in the mix are only proxies
for individual attacks. This cannot measure player or display latency.
"""
import argparse
from collections import defaultdict
from copy import copy
from pathlib import Path
import sys

import numpy as np
from scipy.ndimage import uniform_filter1d
from scipy.signal import find_peaks

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tools.check_hook_audio import clip_for, evidence, spectrum
from tools.check_play_along import original
from wled_audio.game import DIFF_KEYS, build_chart
from wled_audio.learn import LearnedSong, SONG_DIR
from wled_audio.musical_timeline import Timeline, Track


def attacks(peaks):
    """Centres of strong same-pitch rises, in 10 ms frames.

    Compare 30 ms before and after each frame. Require a 6 dB rise into
    one of the five strongest spectral peaks, above the pitch's noise floor.
    """
    smooth = uniform_filter1d(peaks, 3, axis=0)
    before, after = smooth[:-6], smooth[6:]
    floor = np.partition(after, -5, axis=1)[:, -5]
    result = {}
    for p in np.flatnonzero(peaks.any(axis=0)):
        gain = after[:, p] - before[:, p]
        ii, _ = find_peaks(gain, distance=10, height=max(.001, .08 * peaks[:, p].max()))
        keep = (after[ii, p] >= floor[ii]) & (after[ii, p] > 2 * before[ii, p])
        result[p] = ii[keep] + 3
    return result


def errors(times, pitch, rises, *, harmonic=False):
    """Nearest matches within 150 ms, assigning each detected attack at most once."""
    pairs = []
    for i, (frame, midi) in enumerate(zip(np.rint(times * 100).astype(int), pitch)):
        for p in ((midi, midi + 12) if harmonic else (midi,)):
            for event in rises.get(p, ()):
                delta = frame - event
                if abs(delta) <= 15:
                    pairs.append((abs(delta), i, p, event, delta))
    offsets = np.full(len(times), np.nan)
    used = set()
    for _, i, p, event, delta in sorted(pairs):
        if (p, event) not in used and np.isnan(offsets[i]):
            used.add((p, event))
            offsets[i] = delta * 10
    return offsets


def measure(c, peaks, rises, start):
    length = (len(peaks) - 1) / 100
    mask = (c.t >= start + .25) & (c.t < start + length - .25)
    t, pitch = c.t[mask] - start, c.pitch[mask].astype(int)
    exact = errors(t, pitch, rises)
    # A singer's second harmonic may be more audible than the fundamental.
    either = errors(t, pitch, rises, harmonic=True)
    shifted = .25 + (t - .25 + 1.71) % (length - .5)
    control = errors(shifted, pitch, rises, harmonic=True)
    prominent, _ = evidence(peaks, t, pitch)
    octave, _ = evidence(peaks, t, pitch + 12)
    in_riff = np.zeros(len(c.t), bool)
    for r in c.riffs:
        in_riff[r.first:r.stop] = True
    lane = c.lane[mask]
    close = np.diff(t) <= .65
    change = np.diff(pitch)
    leaps = abs(change[close]) >= 12
    contour = (change * np.diff(lane))[close & (change != 0)] > 0
    # A pitch may map to a different finger after the hand position changes.
    recent, stable = {}, []
    run = long_runs = 0
    for i, (at, note, pad) in enumerate(zip(t, pitch, lane)):
        if note in recent and at - recent[note][0] <= 4:
            stable.append(recent[note][1] == pad)
        recent[note] = at, pad
        run = run + 1 if i and close[i-1] and pad == lane[i-1] else 1
        long_runs += int(run == 4)
    return dict(exact=exact, either=either, control=control, prominent=prominent,
                supported=prominent | octave, riff=in_riff[mask], leaps=leaps,
                contour=contour, stable=np.array(stable, bool), runs=[long_runs])


def summarize(rows):
    if not rows:
        return "no aligned maps"
    data = {key: np.concatenate([r[key] for r in rows]) for key in rows[0]}
    total = len(data["exact"])
    if not total:
        return "no targets"
    valid = data["either"][np.isfinite(data["either"])]
    timing = (f"matched {len(valid)}, median {np.median(valid):+.0f}ms, "
              f"p90 absolute {np.percentile(abs(valid), 90):.0f}ms" if len(valid) else "no matches")
    def rate(key):
        return f"{data[key].mean():.1%}" if len(data[key]) else "n/a"

    def within(key):
        return np.mean(abs(data[key]) <= 40)

    return (f"{total} targets, prominent {data['prominent'].mean():.1%}/{data['supported'].mean():.1%}, "
            f"within 40ms {within('exact'):.1%}/{within('either'):.1%} (shifted {within('control'):.1%}), "
            f"{timing}, octave jumps {rate('leaps')}, riff share {rate('riff')}, "
            f"correct pad direction {rate('contour')}, same pad on return {rate('stable')}, "
            f"{data['runs'].sum()} same-pad runs of 4+")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("ids", nargs="*", help="song IDs, defaults to all saved maps")
    parser.add_argument("-d", "--difficulty", choices=DIFF_KEYS, default="normal")
    parser.add_argument("--contains", default="", help="substring of saved track title")
    parser.add_argument("--leads-only", action="store_true", help="compare only maps with saved separated leads")
    parser.add_argument("--per-song", action="store_true")
    args = parser.parse_args()
    paths = sorted(Path(SONG_DIR).glob("????????.npz"))
    if args.ids and set(args.ids) - {p.stem for p in paths}:
        parser.error("unknown song ID")
    totals, clips = defaultdict(list), set()
    inspected = leads = 0
    print("Paired rates are exact pitch / including second harmonic. Offsets use the latter.")
    for path in paths:
        if args.ids and path.stem not in args.ids:
            continue
        song = LearnedSong(path)
        if args.contains.casefold() not in song.meta["title"].casefold():
            continue
        line = song.timeline = Timeline.load(song)
        has_lead = bool(line and line.melody.events)
        if args.leads_only and not has_lead:
            continue
        inspected += 1
        clip = clip_for(song)
        if clip is None:
            continue
        source, wave, start, r = clip
        clips.add(source)
        leads += int(has_lead)
        peaks = spectrum(wave)
        rises = attacks(peaks)
        current = build_chart(song, args.difficulty, "along")
        fallback = current
        if has_lead:
            # Remove only the separated lead track in memory. Keep the
            # exact same map and recording for both versions.
            plain = copy(song)
            plain.timeline = copy(line)
            plain.timeline.melody = Track(())
            fallback = build_chart(plain, args.difficulty, "along")
        if args.per_song:
            print(f"{path.stem} offset {start:.2f}s r={r:.3f}, saved leads {has_lead}")
        for label, chart in (("original", original(song, args.difficulty)),
                             ("without leads", fallback), ("current", current)):
            row = measure(chart, peaks, rises, start)
            totals[label].append(row)
            if args.per_song:
                print(f"  {label}: {summarize([row])}")
    if not clips:
        parser.error("no aligned previews")
    print(f"{len(totals['current'])}/{inspected} matched maps, {len(clips)} distinct previews, "
          f"{leads} maps with saved leads, difficulty {args.difficulty}")
    for label, rows in totals.items():
        print(f"{label}: {summarize(rows)}")


if __name__ == "__main__":
    main()
