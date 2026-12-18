"""Read-only replay of saved RAVE timelines. No downloads, MIDI, audio, scores or player controls.

python tools/check_performance.py --play a117d4a8 4c38594c
Omit IDs to inspect the whole library. --play additionally runs each new mode at 60 Hz.
"""
import argparse
from collections import Counter
import csv
from pathlib import Path
import sys
import time

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from wled_audio.game import DETAILED, DIFF_KEYS, MISSED, PERFECT, Game, build_chart
from wled_audio.performance import LEVELS
from wled_audio.learn import LearnedSong, SONG_DIR
from wled_audio.musical_timeline import Timeline


class Replay(Game):
    @staticmethod
    def _recover_volume():
        pass

    def _set_volume(self):
        pass


def replay(song, mode, diff="normal"):
    game = Replay(settings=dict(game_mode=mode, game_diff=diff, game_autoplay=True,
                                game_sound="off", game_duck=False), scores=None)
    game.start()
    start = max(0., song.pos0-1.1)
    peak = {}
    for i in range(int((song.end-start)*60)+2):
        t = start+i/60
        game.tick(t+10, 1/60, song.meta["key"], song, t)
        if game._ended:
            break
        for p in game.players:
            peak[p.idx] = (p.counts[PERFECT], p.counts[MISSED], p.holds_done, p.holds_all)
    return list(peak.values())


def timing_trial(song, diff):
    """Press each bass pad once with deterministic jitter, including early key-ups."""
    game = Replay(settings=dict(game_mode="bass", game_diff=diff, game_teach=False,
                                game_sound="off", game_duck=False))
    game.start()
    t = max(0., song.pos0-1.1)
    game.tick(t+10, 1/60, song.meta["key"], song, t)
    p, c = game.players[0], game.chart
    rng = np.random.default_rng(42)
    events = []
    for a, lane, duration in zip(c.t, c.lane, c.dur):
        events.append((a+np.clip(rng.normal(.010, .036), -.103, .103), int(lane), True))
        if duration:
            release = a + duration + np.clip(rng.normal(-.025, .025), -.11, .07)
            events.append((release, int(lane), False))
    events.sort()
    j = 0
    while t < song.end-.08:
        t += 1/60
        while j < len(events) and events[j][0] <= t:
            stamp, lane, down = events[j]
            (game.press if down else game.release)(lane, stamp=stamp+10)
            j += 1
        game.tick(t+10, 1/60, song.meta["key"], song, t)
    judged = sum(p.counts.values())
    return dict(judged=judged, perfect=p.counts[PERFECT], missed=p.counts[MISSED],
                unjudged=len(c.t)-judged, holds=p.holds_all, completed=p.holds_done)


def inspect(path, play=False, jitter=False):
    song = LearnedSong(path)
    line = song.timeline = Timeline.load(song)
    if line is None:
        return None
    row = dict(id=path.stem, title=song.meta["title"], genre=song.genre, seconds=round(song.end-song.pos0, 2),
               estimates=len(line.bassline.events), accepted=len(line.bass.events))
    for diff in DIFF_KEYS:
        start = time.perf_counter()
        c = build_chart(song, diff, "bass")
        row[diff] = len(c.t)
        row[diff+"_ms"] = round((time.perf_counter()-start)*1000, 1)
        if not len(c.t):
            continue
        assert np.all(c.t>=song.pos0) and np.all(c.t+c.dur <= song.end+1e-6)
        assert np.all(np.diff(c.t) >= LEVELS[diff][0]-1e-6)
        assert np.all(c.t[:-1]+c.dur[:-1] <= c.t[1:]-.09)
        assert all(c.pad_map.at(t)[lane] == p for t,lane,p in zip(c.t,c.lane,c.pitch))
        assert np.all((c.pitch>=24)&(c.pitch<=60))
        if diff == "normal":
            row["holds"] = int(np.sum(c.dur>0))
            row["riff_visits"] = len(c.riffs)
            row["hand_changes"] = len(c.pad_map.changes)
    for t in np.linspace(song.pos0, song.end, 80):
        sample = np.zeros(108, np.float32)
        line.write(sample, t)
        line.accents(sample[0:8], t)
        assert np.isfinite(sample).all()
    if jitter:
        for diff in ("normal", "expert"):
            for key, value in timing_trial(song, diff).items():
                row[f"{diff}_trial_{key}"] = value
    if play:
        for mode in DETAILED:
            played = replay(song, mode)
            row[mode+"_perfect"] = sum(p[0] for p in played)
            row[mode+"_miss"] = sum(p[1] for p in played)
            row[mode+"_dropped"] = sum(p[3]-p[2] for p in played)
    return row


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("ids", nargs="*")
    parser.add_argument("--play", action="store_true")
    parser.add_argument("--jitter", action="store_true", help="Replay Normal and Expert with simulated timing errors")
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    paths = sorted(Path(SONG_DIR).glob("????????.npz"))
    rows = []
    for path in paths:
        if args.ids and path.stem not in args.ids:
            continue
        try:
            row = inspect(path, args.play, args.jitter)
        except Exception:
            print("Failed", path.stem)
            raise
        if row:
            rows.append(row)
            if args.play:
                print(path.stem, row["normal"], {m: (row[m+"_perfect"],row[m+"_miss"],row[m+"_dropped"]) for m in DETAILED})
    print(len(rows), "timelines", Counter(r["genre"] for r in rows))
    for key in DIFF_KEYS:
        print(key, sum(r[key] for r in rows), "targets,", sum(bool(r[key]) for r in rows), "charts")
    if args.out and rows:
        with args.out.open("w", newline="", encoding="utf-8-sig") as file:
            csvout = csv.DictWriter(file, fieldnames=list(dict.fromkeys(k for row in rows for k in row)))
            csvout.writeheader()
            for row in rows:
                if row["title"].startswith(("=", "+", "-", "@")):
                    row["title"] = "'"+row["title"]
                csvout.writerow(row)
