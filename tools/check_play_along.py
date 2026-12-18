"""Read-only comparison against the original Play Along pitch tracker.

python tools/check_play_along.py                     # all saved maps, all levels
python tools/check_play_along.py -d normal --play   # also autoplay at 60 Hz
python tools/check_play_along.py --play a117d4a8 4c38594c

Continuity and repetition are proxies, not listener ratings. No playback,
downloads, input devices, score files or player volume controls are needed.
"""
import argparse
from collections import Counter, defaultdict
from pathlib import Path
import sys
import time
from types import SimpleNamespace

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from wled_audio.game import (DIFF_KEYS, FREE_NOTES, HELD, PERFECT, Chart, Game,
                             build_chart, song_scale)
from wled_audio.learn import LearnedSong, SONG_DIR
from wled_audio.musical_timeline import Timeline
from wled_audio.play_along import _notes, assign_pads, estimated_lead


def original(song, diff):
    scale = song_scale(song.tone, song.tclr) if song.tone is not None and song.tclr is not None else None
    notes = _notes(song, diff)
    if not notes and song.timeline:
        notes = estimated_lead(song, diff)
    t, lane, dur, pitch, pads = assign_pads(song, notes, scale or FREE_NOTES)
    return Chart(song.meta["key"], "", diff, t, lane, song.downbeats, song.end, dur,
                 mode="along", pitch=pitch, pad_map=pads)


class Replay(Game):
    @staticmethod
    def _recover_volume():
        pass

    def _set_volume(self):
        pass


def replay(song, chart):
    settings = dict(game_mode="along", game_diff=chart.diff, game_autoplay=True,
                    game_sound="off", game_duck=False, game_teach=False)
    game = Replay(settings=settings, scores=SimpleNamespace(best=lambda *_: 0))
    game.start()
    game._timeline = song.timeline
    game._charts[id(song), game.diff, game.mode, game.part] = chart
    start = max(0., song.pos0 - 1.1)
    for i in range(int((song.end - start) * 60) + 2):
        t = start + i / 60
        game.tick(t + 10, 1 / 60, song.meta["key"], song, t)
        if i == 0:
            played = game.chart  # keep the live copy even after Game resets
        if game._ended:
            break
    if not game._ended or not np.array_equal(played.t, chart.t):
        raise ValueError("autoplay failed to finish this chart")
    imperfect = np.count_nonzero(played.state != PERFECT)
    dropped = np.count_nonzero((played.dur > 0) & (played.hold != HELD))
    if imperfect or dropped:
        raise ValueError(f"{imperfect} non-perfect targets, {dropped} incomplete holds")


def validate(song, c):
    n = len(c.t)
    if not all(len(a) == n and np.isfinite(a).all() for a in (c.t, c.dur, c.lane, c.pitch)):
        raise ValueError("invalid chart arrays")
    if not n:
        return
    if not (np.all((0 <= c.lane) & (c.lane < 4)) and np.all((0 < c.pitch) & (c.pitch <= 127))):
        raise ValueError("out-of-range pad or pitch")
    if not (song.pos0 <= c.t[0] and c.t[-1] < song.end and np.all(c.dur >= 0)
            and np.all(np.diff(c.t) > 0) and np.all(c.t + c.dur <= np.r_[c.t[1:], song.end] + 1e-6)):
        raise ValueError("out-of-bounds or overlapping targets")
    pads = c.pad_map
    if not pads or len(pads.notes) != len(pads.changes) + 1 or not np.all(np.diff(pads.changes) > 0):
        raise ValueError("missing or unsorted hand positions")
    if any(len(hand) != 4 or sorted(set(hand)) != list(hand) for hand in pads.notes):
        raise ValueError("expected four ascending pitches per hand position")
    if any(pads.at(t)[lane] != p for t, lane, p in zip(c.t, c.lane, c.pitch)):
        raise ValueError("pad does not play its target pitch")
    gates = np.asarray(pads.gates)
    if len(gates) != n or not (np.all(gates > 0) and np.all(c.t + gates <= song.end + 1e-6)):
        raise ValueError("invalid sounding lengths")
    end = 0
    for riff in c.riffs:
        if not end <= riff.first < riff.stop <= n:
            raise ValueError("invalid or overlapping riff boundaries")
        end = riff.stop


def measure(song, c):
    n = len(c.t)
    m = Counter(charts=1, empty=int(n == 0), notes=n, seconds=song.end - song.pos0)
    if not n:
        return m
    gaps = np.diff(c.t)
    close = gaps <= .65
    m.update(holds=int((c.dur > 0).sum()), changes=len(c.pad_map.changes),
             close=int(close.sum()), leaps=int((close & (abs(np.diff(c.pitch)) >= 12)).sum()),
             rests=int((gaps - c.dur[:-1] > 8).sum()), riffs=len(c.riffs),
             riff_notes=sum(r.stop - r.first for r in c.riffs), without_riff=int(not c.riffs))
    # Check short-term pitch-to-pad stability independent of the riff labels.
    last = {}
    for t, pitch, lane in zip(c.t, c.pitch, c.lane):
        if pitch in last and t - last[pitch][0] <= 4:
            m["repeats"] += 1
            m["stable"] += int(last[pitch][1] == lane)
        last[pitch] = t, lane
    # Compare every return with the first visit, including transposed riffs.
    first = {}
    in_riff = np.zeros(n, bool)
    for r in c.riffs:
        in_riff[r.first:r.stop] = True
        fingers = tuple(c.lane[r.first:r.stop])
        if r.number in first:
            m["returns"] += 1
            m["same"] += int(fingers == first[r.number])
        else:
            first[r.number] = fingers
    # Section labels are estimates. They describe the mix around an attack,
    # not which instrument or voice produced that pitch.
    if song.timeline:
        for voice in song.timeline.voices.events:
            if voice.label in ("Vocal", "Instrumental"):
                i, j = c.t.searchsorted([voice.start, voice.end])
                m[voice.label] += j - i
                m[voice.label + "_riff"] += in_riff[i:j].sum()
    sections = song.timeline.sections if song.timeline else song.sections
    for start, end, label in sections:
        if label in ("chorus", "drop"):
            i, j = c.t.searchsorted([start, end])
            m["peak"] += j - i
            m["peak_riff"] += in_riff[i:j].sum()
    return m


def summary(m, costs, gaps):
    def pct(a, b):
        return f"{100 * m[a] / m[b]:.1f}%" if m[b] else "n/a"

    minutes = max(m["seconds"] / 60, 1e-6)
    p50, p95 = np.percentile(costs, [50, 95])
    minimum = f"{min(gaps)*1000:.0f}ms" if gaps else "n/a"
    return (f"{m['charts']} charts ({m['empty']} empty), {m['notes']} targets "
            f"({m['notes']/minutes:.1f}/min), {m['holds']} holds, min gap {minimum}, "
            f"{m['rests']} rests >8s\n"
            f"  octave jumps {pct('leaps', 'close')} of {m['close']} adjacent attacks within 650ms, "
            f"{m['changes']/minutes:.1f} hand changes/min, same pad within 4s {pct('stable', 'repeats')}\n"
            f"  {m['riffs']} riff visits ({pct('riff_notes', 'notes')} of targets), "
            f"{m['without_riff']} nonempty charts without riffs, "
            f"same fingering {pct('same', 'returns')} of {m['returns']} returns, "
            f"build p50/p95 {p50:.1f}/{p95:.1f}ms\n"
            f"  targets in riffs by section: Vocal {pct('Vocal_riff', 'Vocal')}, "
            f"Instrumental {pct('Instrumental_riff', 'Instrumental')}, "
            f"chorus/drop {pct('peak_riff', 'peak')}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("ids", nargs="*", help="saved song IDs (default: entire library)")
    parser.add_argument("-d", "--difficulty", choices=["all", *DIFF_KEYS], default="all")
    parser.add_argument("--play", action="store_true", help="autoplay every nonempty current chart at 60 Hz")
    args = parser.parse_args()
    levels = DIFF_KEYS if args.difficulty == "all" else [args.difficulty]
    paths = sorted(Path(SONG_DIR).glob("????????.npz"))
    if args.ids:
        paths = [p for p in paths if p.stem in args.ids]
        if set(args.ids) - {p.stem for p in paths}:
            parser.error("unknown song ID")
    if not paths:
        parser.error("no learned songs found")
    totals, costs, gaps = defaultdict(Counter), defaultdict(list), defaultdict(list)
    detailed = failures = played = lost = 0
    for path in paths:
        try:
            song = LearnedSong(path)
            song.timeline = Timeline.load(song)
            detailed += int(song.timeline is not None)
        except Exception as exc:
            print(path.stem, "load error", repr(exc), file=sys.stderr)
            failures += 1
            continue
        for diff in levels:
            try:
                for label in ("original", "current"):
                    key = diff, label
                    start = time.perf_counter()
                    c = original(song, diff) if label == "original" else build_chart(song, diff, "along")
                    costs[key].append((time.perf_counter() - start) * 1000)
                    validate(song, c)
                    totals[key].update(measure(song, c))
                    if len(c.t) > 1:
                        gaps[key].append(np.diff(c.t).min())
                    if label == "original":
                        had_notes = bool(len(c.t))
                if had_notes and not len(c.t):
                    print(path.stem, diff, "lost all targets", file=sys.stderr)
                    lost += 1
                if args.play and len(c.t):
                    replay(song, c)
                    played += 1
            except Exception as exc:
                print(path.stem, diff, label, repr(exc), file=sys.stderr)
                failures += 1
    print(len(paths), "songs,", detailed, "detailed maps,", played, "autoplay passes,",
          failures, "errors,", lost, "newly empty charts")
    for key, counts in totals.items():
        print(*key, summary(counts, costs[key], gaps[key]))
    return int(bool(failures or lost))


if __name__ == "__main__":
    sys.exit(main())
