"""Pad timing against known audio and delayed analysis, without audio devices."""
import unittest
from unittest.mock import Mock, patch

import numpy as np

from tests.test_play_along import song
from tests.test_recognition import SR, analyze, song_data
from wled_audio.game import Chart, DIFF_KEYS, Game, HOLDING, PERFECT, PENDING, build_chart
from wled_audio.musical_timeline import Timeline
from wled_audio.preview import PreviewSong


class PadChartTests(unittest.TestCase):
    def test_audio_to_syncopated_pads_with_misleading_grid_and_no_drums(self):
        phrase = [(60, .21), (62, .24), (65, .60), (64, .34)]
        audio = []
        for midi, length in [(0, .27), *phrase, (0, .48), *phrase, (0, .20)]:
            t = np.arange(round(SR * length)) / SR
            hz = 440 * 2 ** ((midi - 69) / 12) if midi else 0.
            audio.append(.25 * np.sin(2 * np.pi * hz * t))
        rec = analyze(np.concatenate(audio).astype(np.float32))
        data = song_data(rec)
        data["arrays"].update(tone=rec.tone[:rec.n], tclr=rec.tclr[:rec.n])
        s = PreviewSong(data, {})
        s.set_pos0(7.)
        s.beats = s.pos0 + np.arange(.09, 3.7, .5)
        s.downbeats = s.beats[::4]
        for part in ("auto", "tune"):
            c = build_chart(s, part=part)
            np.testing.assert_allclose(c.t - s.pos0, [.27, .48, .72, 1.32, 2.14, 2.35, 2.59, 3.19], atol=.015)
            np.testing.assert_array_equal(c.pitch, [60, 62, 65, 64] * 2)
            np.testing.assert_array_equal(c.lane, [0, 1, 3, 2] * 2)
            self.assertTrue(np.all(c.dur[[2, 6]] >= .45))
        self.assertFalse(len(build_chart(s, mode="kit").t))

    def test_two_pitch_sources_fill_gaps_without_double_scoring_or_losing_rests(self):
        s = song([(13, 69, 60), (142, 175, 65)], pos0=5.)
        s.timeline = Timeline(s, dict(notes=[
            dict(start=.12, end=.68, midi=60), dict(start=.75, end=1.03, midi=62),
            dict(start=1.44, end=1.72, midi=65), dict(start=2., end=2.2, midi=69, confidence=.2),
            dict(start=7.65, end=8.1, midi=64)]))
        s.flags[13] = 1
        s.bands[13:69, 8] = 255
        s.drops = [s.pos0 + 4.]
        s.beats = s.pos0 + np.arange(1., 7., .5)
        for mode in ("pads", "duel", "keys"):
            c = build_chart(s, mode=mode, part="tune")
            np.testing.assert_array_equal(c.pitch, [60, 62, 65, 64])
            np.testing.assert_allclose(c.t - s.pos0, [.13, .75, 1.42, 7.65], atol=.021)
            self.assertFalse(c.big.any())
            self.assertTrue(np.all(c.t + c.dur <= s.end))

    def test_legacy_brightness_and_detailed_notes_when_no_pitch_was_recorded(self):
        s = song()
        s.tone = s.tclr = None
        for a, band in [(63, 9), (114, 12)]:
            s.flags[a] = 1
            s.bands[a:a+12, band] = 240
        c = build_chart(s, part="tune")
        np.testing.assert_allclose(c.t, [.63, 1.14])
        self.assertLess(c.lane[0], c.lane[1])
        np.testing.assert_array_equal(c.pitch, [-1, -1])
        s.timeline = Timeline(s, dict(notes=[dict(start=.6, end=1., midi=61),
                                              dict(start=1.12, end=1.7, midi=68)]))
        c = build_chart(s, part="tune")
        np.testing.assert_allclose(c.t, [.63, 1.14])
        np.testing.assert_array_equal(c.pitch, [61, 68])

    def test_simplifying_a_riff_keeps_its_attack_times(self):
        events = [(11 + i * 14, 25 + i * 14, 60 + i % 4) for i in range(32)]
        s = song(events)
        s.beats = np.arange(0., 8., .5)
        s.downbeats = s.beats[::4]
        counts = []
        for diff in DIFF_KEYS:
            c = build_chart(s, diff, part="tune")
            self.assertTrue(set(np.rint(c.t * 100)).issubset({a for a, _, _ in events}))
            np.testing.assert_array_equal(c.t, build_chart(s, diff, part="tune").t)
            counts.append(len(c.t))
        self.assertEqual(counts, sorted(counts))
        self.assertGreater(counts[-1], counts[0])

    def test_auto_changes_parts_but_drum_break_and_tune_rest_are_respected(self):
        s = song([(20, 91, 62), (123, 170, 64), (235, 280, 67)], pos0=12.)
        s.beats = s.pos0 + np.arange(0., 8., .5)
        s.downbeats = s.beats[::4]
        hits = [4.08, 4.52, 5.09, 5.51, 6.12, 6.51]
        s.timeline = Timeline(s, dict(drums=[dict(start=a, end=a+.09, label="kick") for a in hits]))
        s.drops = [s.pos0 + 3.5, s.pos0 + 4.04]
        c = build_chart(s)
        np.testing.assert_allclose(np.unique(c.t) - s.pos0, [.20, 1.23, 2.35, *hits])
        np.testing.assert_allclose(c.t[c.big] - s.pos0, [4.08] * 4)
        np.testing.assert_allclose(build_chart(s, part="drums").t - s.pos0, hits)
        np.testing.assert_allclose(build_chart(s, part="tune").t - s.pos0, [.20, 1.23, 2.35])

    def test_late_analysis_keeps_held_and_visible_notes_and_both_scores(self):
        s = song()
        for mode in ("pads", "kit", "duel"):
            with self.subTest(mode=mode), patch.object(Game, "_recover_volume", staticmethod(lambda: None)):
                g = Game(settings=dict(game_sound="off", game_duck=False), scores=Mock())
                g.start(mode=mode)
                old = Chart("test", "Test", "normal", [1.2, 2.8, 4.], [1, 0, 3], [], 8.,
                            dur=[.6, 0, 0], mode=mode)
                new = Chart("test", "Test", "normal", [1.3, 2.9, 4.23, 6.2], [0, 1, 2, 3], [], 8., mode=mode)
                s.timeline = None
                with patch("wled_audio.game.build_chart", side_effect=[old, new]):
                    g.tick(100., .01, "test", s, 0.)
                    for p in g.players:
                        g.press(1, stamp=101.2, player=p.idx)
                    g.tick(101.2, .1, "test", s, 1.2)
                    s.timeline = Timeline(s, {})
                    g.tick(101.21, .01, "test", s, 1.21)
                    g.tick(101.22, .01, "test", s, 1.22)
                for p in g.players:
                    self.assertEqual(p.combo, 1)
                    self.assertEqual(p.holding[1], 0)
                    self.assertEqual(p.chart.hold[0], HOLDING)
                    np.testing.assert_allclose(p.chart.t, [1.2, 2.8, 4.23, 6.2])
                    self.assertEqual(list(p.chart.state), [PERFECT, PENDING, PENDING, PENDING])
