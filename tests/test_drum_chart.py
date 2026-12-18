"""Drum charts follow attack times, including off-grid playing and rests."""
import unittest

import numpy as np

from tests.test_play_along import song
from tests.test_recognition import SR, analyze, song_data
from wled_audio.game import DIFFS, DRUMS, build_chart, drum_notes
from wled_audio.musical_timeline import Timeline
from wled_audio.preview import PreviewSong


def performance(events, seconds=8, levels=()):
    s = song(pos0=17., n=seconds*100)
    drums = [dict(start=t, end=t+.08, label=label, confidence=c) for t, label, c in events]
    s.timeline = Timeline(s, dict(drums=drums, stem_levels=list(levels)))
    return s


class DrumChartTests(unittest.TestCase):
    def test_partial_recording_keeps_pickup_swing_and_ending(self):
        hits = [.12, 1.029, 1.32, 1.53, 2.01, 2.32, 2.53, 7.72]
        labels = ["kick", "snare", "hi-hat", "kick", "snare", "hi-hat", "kick", "crash"]
        s = performance(zip(hits, labels, [.8]*len(hits)))
        s.beats = s.pos0 + np.arange(1., 6., .5)
        s.downbeats = s.beats[::4]
        s.drops = s.accents = [s.pos0 + 1.029, s.pos0 + 5.]
        for mode in ("kit", "pads"):
            c = build_chart(s, "normal", mode, "drums")
            np.testing.assert_allclose(c.t, np.array(hits) + s.pos0)
            np.testing.assert_array_equal(c.lane, [0, 1, 2, 0, 1, 2, 0, 3])
            np.testing.assert_array_equal(c.kind, c.lane)
            self.assertFalse(c.dur.any())

    def test_concurrent_cymbal_needs_evidence(self):
        s = performance([(.25, "kick", .9), (.26, "crash", .82),
                         (.75, "tom", .9), (1.25, "snare", .8), (1.26, "hi-hat", .4)])
        s.accents = [s.pos0+1.25]
        t, lane, _ = drum_notes(s, "normal", 4)
        np.testing.assert_allclose(t-s.pos0, [.25, .25, 1.25])
        np.testing.assert_array_equal(lane, [0, 3, 1])
        t, lane, _ = drum_notes(s, "easy", 4)
        np.testing.assert_allclose(t-s.pos0, [.25, 1.25])
        np.testing.assert_array_equal(lane, [0, 1])

    def test_stem_rescues_masked_kick_and_vetoes_mix_in_break(self):
        s = performance([(.73, "kick", .86), (1.25, "snare", .77), (2., "kick", .4)], levels=[
            dict(start=0., end=1., dbfs=dict(vocals=-21, drums=-14, other=-20, bass=-10)),
            dict(start=1., end=2., dbfs=dict(vocals=-21, drums=-50, other=-20, bass=-24))])
        s.bands[71:73, 7:20] = 24      # weak snare-like rise where the kick was
        s.bands[125:127, 7:20] = 255
        s.bands[170:172, :5] = 255
        s.bands[325:327, :5] = 255    # no stem levels here, use the mix
        t, lane, _ = drum_notes(s, "normal", 4)
        np.testing.assert_allclose(t-s.pos0, [.73, 3.25], atol=.011)
        np.testing.assert_array_equal(lane, [0, 0])

    def test_short_audio_without_beat_map(self):
        # A real analysis pass, including the first attack through the silence gate.
        t = np.arange(SR) / SR
        noise = np.random.default_rng(42).standard_normal(SR)
        sounds = [np.sin(2*np.pi*60*t)*np.exp(-22*t), noise*np.exp(-42*t),
                  .3*np.diff(noise, prepend=0)*np.exp(-90*t)]
        audio = np.zeros(3*SR, np.float32)
        pattern = [0, 2, 1, 2] * 2
        for i, kind in enumerate(pattern):
            start = round((.13 + .25*i)*SR)
            audio[start:start+SR] += sounds[kind]*.3
        s = PreviewSong(song_data(analyze(audio)), {})
        s.set_pos0(7.)
        s.beats = s.downbeats = np.array([])
        times, lane, _ = drum_notes(s, "hard", 4)
        np.testing.assert_allclose(times-s.pos0, .13 + .25*np.arange(8), atol=.012)
        np.testing.assert_array_equal(lane, pattern)

    def test_silence_and_sustained_tone_are_not_drums(self):
        s = song()
        self.assertFalse(len(drum_notes(s, "expert", 4)[0]))
        s.bands[50:, 9:11] = 255
        self.assertFalse(len(drum_notes(s, "expert", 4)[0]))

    def test_changing_tempo_respects_density_spacing_and_repeatability(self):
        events = []
        for i, t in enumerate(np.arange(.03, 6., .085)):
            # Keep each fill clear of the following downbeat. An attack
            # just before it can legitimately be part of the next bar.
            if 1.52 < t < 1.6 or 3.92 < t < 4.:
                continue
            events.append((t, ["kick", "snare", "hi-hat"][i % 3], .81))
            if i % 4 == 0:
                events.append((t, "crash", .88))
        s = performance(events)
        s.beats = s.pos0 + np.r_[np.arange(0., 1.6, .4), np.arange(1.6, 6.4, .6)]
        s.downbeats = s.pos0 + np.array([0., 1.6, 4., 6.4])
        for diff, cfg in DIFFS.items():
            t, lane, kind = drum_notes(s, diff, 4)
            np.testing.assert_array_equal(lane, kind)
            np.testing.assert_array_equal(t, drum_notes(s, diff, 4)[0])
            self.assertTrue(np.all(np.diff(np.unique(t)) >= cfg["step"]-1e-6))
            for pad in range(4):
                self.assertTrue(np.all(np.diff(t[lane == pad]) >= cfg["gap"]-1e-6))
            bars = np.searchsorted(s.downbeats, t, side="right")-1
            room = np.floor(DRUMS[diff]["rate"] * np.diff(s.downbeats)+.5)
            self.assertTrue(np.all(np.bincount(bars, minlength=len(room)) <= room))
