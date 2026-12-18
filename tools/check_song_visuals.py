"""Direct3D replay using local measurements, without audio, downloads or app settings.

python tools/check_song_visuals.py --csv build/responses.csv a117d4a8 9c8fc8ce 4c38594c

Select a harmonically active passage and a lead passage independently. With the
same clock, LED input and cleared feedback, mute only one set of new uniforms.
Numbers are the percentage of pixels changing by at least 3 SDR code values.
This tests rendering, not whether an instrument was correctly classified.
"""
import argparse
import csv
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tools.render_vis import Features, LOOKS, PALETTES, Renderer, VisState
from wled_audio.learn import HOP_RATE, LearnedSong, SONG_DIR, SongSync
from wled_audio.musical_timeline import Timeline


def load(key):
    song = LearnedSong(Path(SONG_DIR) / (key + ".npz"))
    song.timeline = Timeline.load(song)
    if song.timeline is None:
        raise ValueError(f"{key} has no matching analysis")
    return song


def passages(song):
    line = song.timeline
    choices = []
    peak = max(1., float(song.vol.max()))
    for t in np.arange(line.start+1., line.end-.5, .2):
        parts = np.zeros(28)
        line.visual_parts(parts, t)
        amp = float(song.vol[int((t-line.start)*HOP_RATE)]) / peak
        chord = line.chords.at(t)
        settled = min(1., (t-chord.start)*2.) if chord else 0.
        band = parts[:5].max()
        chord_score = abs(parts[10])*settled + .62*band + .22*amp
        past = line.leads.at(t-.38)
        lead_score = parts[12] + .1*amp + .12*abs(parts[10]) + (.4*past.confidence if past else 0.)
        choices.append((t, chord_score, lead_score))
    chord_time = max(choices, key=lambda x: x[1])[0]
    yield "chord", chord_time
    if line.solo.events:
        solo = max(line.solo.events, key=lambda e: e.confidence)
        yield "tagged", (solo.start + solo.end) * .5
    elif line.leads.events:
        yield "lead", max(choices, key=lambda x: x[2] + .24*(abs(x[0]-chord_time) > 5.))[0]


class Replay:
    def __init__(self, song, palette="neon"):
        self.song = song
        self.sync = SongSync(song)
        self.state = VisState()
        self.pal = PALETTES[palette]
        self.state.set_style(self.pal.lut)
        self.strip = np.uint8(self.pal.lut[::4] * 180)

    def push(self, t):
        now = self.state.t0 + t
        self.sync.set_media(now, t, True)
        f = self.sync.cues.follow(Features(t=now), now, 1/60, 0, self.sync,
                                  (slice(0, 5), slice(5, 16), slice(16, 24)))
        if not f.learned:
            raise RuntimeError(f"No recorded frame at {t:.2f}s")
        self.state.push(now, self.strip, None, f, 0, dict(
            seed=351, title=self.song.meta["title"], role=f.role, roles=self.pal.roles,
            lut=self.pal.lut, music=True, timeline=self.song.timeline, song_position=t))
        return now


def compare(rd, state, now, look):
    parts = state.visual_parts.copy()

    def frame():
        state.motion_id += 1
        # Identical warm-up lets even a feedback material respond to the brush.
        rd.frame(now, look)
        rd.frame(now, look)
        return rd.frame(now, look, grab=True)

    original = frame()
    if original.max(axis=2).std() < 3 or (original.min(axis=2) >= 250).mean() > .6:
        raise RuntimeError(f"{LOOKS[look][1]} lost detail at {now-state.t0:.2f}s")

    def change():
        delta = np.abs(original.astype(np.int16)-frame()).max(axis=2)
        return round(float((delta >= 3).mean()*100), 4)

    result = {}
    for name, spans in (("repeat", ()), ("instruments", (slice(0, 8),)),
                        ("chords", (slice(8, 12), slice(16, 28))), ("spotlight", (slice(12, 16),))):
        for span in spans:
            state.visual_parts[span] = 0.
        result[name] = change()
        state.visual_parts[:] = parts
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("ids", nargs="+")
    parser.add_argument("--csv", type=Path, required=True)
    args = parser.parse_args()
    rd = Renderer(480, 270)
    channels = ("instruments", "chords", "spotlight")
    weakest = np.full((len(LOOKS), len(channels)), np.inf)
    with args.csv.open("w", newline="", encoding="utf-8-sig") as file:
        writer = csv.DictWriter(file, ["song", "look", "passage", "time_s", "focus", "repeat", *channels])
        writer.writeheader()
        for key in args.ids:
            song = load(key)
            print(song.meta["title"], flush=True)
            for tag, t in passages(song):
                replay = Replay(song)
                rd.use(replay.state)
                for i in range(60, -1, -1):
                    now = replay.push(t-i/60)
                state = replay.state
                for i, (_, name) in enumerate(LOOKS):
                    result = compare(rd, state, now, i)
                    writer.writerow(dict(song=song.meta["title"], look=name, passage=tag, time_s=round(t, 3),
                                         focus=round(float(state.visual_parts[12]), 3), **result))
                    for j, channel in enumerate(channels):
                        if (tag == "chord") == (channel != "spotlight"):
                            weakest[i, j] = min(weakest[i, j], result[channel] - result["repeat"])
                file.flush()
    print("Minimum response above repeat noise per look in active passages")
    print("               instruments  chords  spotlight")
    for (_, name), row in zip(LOOKS, weakest):
        print(f"{name:14s}", " ".join(f"{x:5.2f}%" for x in row))
    if not np.isfinite(weakest).all() or (weakest < .1).any():
        raise SystemExit("Some responses below 0.1% of pixels. Check the passages for missing data.")


if __name__ == "__main__":
    main()
