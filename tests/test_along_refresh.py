"""Play Along can receive a new lead while a phrase is already in flight."""
import unittest
from unittest.mock import Mock, patch

import numpy as np

from tests.test_play_along import song
from wled_audio.game import (FREESTYLE, HELD, HOLDING, LEAD, LISTEN, MODE_KEYS, PENDING, PERFECT,
                             TOGETHER, Chart, Game, build_chart)
from wled_audio.musical_timeline import Event, Timeline, Track
from wled_audio.play_along import PadMap, Riff


def phrases(*groups):
    """Four-note phrases with deliberately chart-local lesson numbers."""
    times, lanes, pitches, riffs, maps = [], [], [], [], []
    for at, number, line in groups:
        riffs.append(Riff(len(times), len(times) + 4, number))
        maps.append(tuple(sorted(line)))
        for i, pitch in enumerate(line):
            times.append(at + i * .3)
            lanes.append(maps[-1].index(pitch))
            pitches.append(pitch)
    pads = PadMap(tuple(at - .2 for at, *_ in groups[1:]), tuple(maps), tuple(riffs), (.2,) * len(times))
    return Chart("test", "Test", "normal", times, lanes, [], 12., mode="along", pitch=pitches, pad_map=pads)


class AlongRefreshTests(unittest.TestCase):
    def setUp(self):
        with patch.object(Game, "_recover_volume", staticmethod(lambda: None)):
            self.game = Game(settings=dict(game_mode="along", game_sound="off"), scores=Mock())
        self.game.start()

    def check_map(self, c):
        pads = c.pad_map
        self.assertEqual(len(pads.gates), len(c.t))
        self.assertEqual(len(pads.changes) + 1, len(pads.notes))
        self.assertTrue(np.all(np.diff(pads.changes) > 0))
        for t, lane, pitch in zip(c.t, c.lane, c.pitch):
            self.assertEqual(pads.at(t)[lane], pitch)

    def test_arrival_during_hold_keeps_score_targets_and_live_pitches(self):
        g = self.game
        s = song([(120, 180, 60), (260, 290, 64), (570, 600, 69)], n=900)
        g.tick(100., .01, "test", s, 0.)
        old = g.chart
        g.press(old.lane[0], stamp=101.2)
        g.tick(101.2, .1, "test", s, 1.2)
        pads = g.pad_notes()
        s.timeline = Timeline(s, dict(notes=[dict(start=t, end=t+.26, midi=m, confidence=.99) for t, m in
                                              [(.5, 70), (4.5, 67), (5.2, 71), (7., 74), (7.7, 66)]]))
        detailed = build_chart(s, mode="along")
        g.tick(101.21, .01, "test", s, 1.21)
        c, p = g.chart, g.players[0]
        self.assertEqual((p.combo, c.state[0], c.hold[0], p.holding[c.lane[0]]), (1, PERFECT, HOLDING, 0))
        self.assertEqual(g.pad_notes(), pads)
        self.assertEqual(c.pad_map.gates[:2], old.pad_map.gates[:2])
        for field in ("t", "pitch", "lane", "dur"):
            expected = np.r_[getattr(old, field)[:2], getattr(detailed, field)[detailed.t > 3.21]]
            np.testing.assert_array_equal(getattr(c, field), expected)
        self.assertIn(4.5, c.t)
        self.check_map(c)
        g.release(c.lane[0], stamp=101.8)
        g.tick(101.8, .1, "test", s, 1.8)
        self.assertEqual(c.hold[0], HELD)
        for i in (1, 2):
            g.press(c.lane[i], stamp=100. + c.t[i])
            g.tick(100. + c.t[i], .1, "test", s, c.t[i])
        self.assertEqual((p.combo, p.counts[PERFECT]), (3, 3))
        # A replay should use the entire detailed lead from its pickup.
        g.tick(109., .1, "test", s, 9.)
        g.tick(109.1, .1, "test", s, 0.)
        np.testing.assert_array_equal(g.chart.t, detailed.t)

    def test_pickup_before_any_visible_targets(self):
        g = self.game
        s = song([(520, 600, 60)])
        g.tick(100., .01, "test", s, 0.)
        s.timeline = Timeline(s, dict(notes=[dict(start=.7, end=1.1, midi=65)]))
        g.tick(100.04, .04, "test", s, .04)
        self.assertAlmostEqual(g.chart.t[0], .7)
        self.assertEqual(g.chart.state[0], PENDING)
        self.check_map(g.chart)

    def test_partial_leads_before_full_analysis_preserve_a_live_hold(self):
        g, s = self.game, song()
        s.timeline = None
        lead = [Event(1.2, 1.8, "vocal", .95, 60), Event(2.6, 2.9, "vocal", .95, 64)]
        with patch("wled_audio.game.build_chart", wraps=build_chart) as make:
            g.tick(100., .01, "test", s, 0.)
            self.assertFalse(len(g.chart.t))
            s.hook_track = Track(lead)
            g.tick(100.05, .05, "test", s, .05)
            np.testing.assert_array_equal(g.chart.pitch, [60, 64])
            lane = g.chart.lane[0]
            g.press(lane, stamp=101.2)
            g.tick(101.2, .1, "test", s, 1.2)
            # A revision corrects a target already on screen and adds more.
            lead[1] = Event(2.6, 2.9, "vocal", .99, 65)
            for i, pitch in enumerate((67, 69), 1):
                lead.append(Event(2.6 + i, 2.9 + i, "vocal", .95, pitch))
                s.hook_track = Track(lead)
                g.tick(101.2 + i/100, .01, "test", s, 1.2 + i/100)
                p = g.players[0]
                self.assertEqual((p.combo, p.holding[lane], g.chart.hold[0]), (1, 0, HOLDING))
                np.testing.assert_array_equal(g.chart.pitch, [60, 64, 67, 69][:2+i])
                self.check_map(g.chart)
            g.tick(101.23, .01, "test", s, 1.23)
            self.assertEqual(make.call_count, 4)
            self.assertIsNone(s.timeline)
            np.testing.assert_array_equal(g._chart_for(s).pitch, [60, 65, 67, 69])

    def test_lead_can_arrive_after_a_timeline_and_revert_to_the_saved_melody(self):
        g, s = self.game, song()
        s.timeline = Timeline(s, dict(melody=[
            dict(start=1.2, end=1.5, midi=60, label="vocal"),
            dict(start=4., end=4.3, midi=65, label="vocal")]))
        g.tick(100., .01, "test", s, 0.)
        np.testing.assert_array_equal(g.chart.pitch, [60, 65])
        s.hook_track = Track([Event(1.2, 1.5, "vocal", .95, 61), Event(4.5, 4.8, "vocal", .95, 67)])
        g.tick(100.1, .1, "test", s, .1)
        np.testing.assert_array_equal(g.chart.pitch, [60, 67])
        self.check_map(g.chart)
        s.hook_track = None
        g.tick(100.2, .1, "test", s, .2)
        np.testing.assert_array_equal(g.chart.pitch, [60, 65])
        self.check_map(g.chart)

    def test_early_lead_updates_do_not_rebuild_other_modes(self):
        g = self.game
        for mode in MODE_KEYS:
            if mode == "along":
                continue
            with self.subTest(mode=mode), patch("wled_audio.game.build_chart", wraps=build_chart) as make:
                s = song()
                g.start(mode=mode)
                g.tick(100., .01, "test", s, 0.)
                original, cached = g.chart, g._chart_for(s)
                s.hook_track = Track([Event(1.2, 1.8, "vocal", .9, 60)])
                g.tick(100.1, .1, "test", s, .1)
                self.assertIs(g.chart, original)
                self.assertIs(g._chart_for(s), cached)
                self.assertEqual(make.call_count, 1)

    def test_complete_visible_lesson_and_continue_matching_returns_only(self):
        g, s = self.game, song(n=1200)
        hook, other = (60, 64, 67, 62), (63, 65, 66, 70)
        old = phrases((.2, 1, hook), (2.8, 1, hook))
        new = phrases((3.45, 1, other), (5.2, 1, other), (7.2, 2, hook), (9.2, 2, hook))
        with patch("wled_audio.game.build_chart", side_effect=[old, new]):
            g.tick(100., .01, "test", s, 0.)
            g.tick(101.12, .1, "test", s, 1.12)
            p = g.players[0]
            cursor = p.guide_next, p.next_miss, p.guide_until.copy()
            s.timeline = Timeline(s, {})
            g.tick(101.15, .03, "test", s, 1.15)
        c = g.chart
        self.assertEqual(cursor, (p.guide_next, p.next_miss, p.guide_until))
        self.assertEqual(c.visits, {1: LISTEN})
        self.assertEqual([r.first for r in c.riffs], [0, 4, 10, 14, 18])
        self.assertEqual(list(c.stage), [LISTEN]*4 + [TOGETHER]*4 + [0]*2 + [LISTEN]*4 + [LEAD]*4 + [FREESTYLE]*4)
        self.assertEqual(list(c.optional[-4:]), [True, True, True, False])
        self.check_map(c)
        # Skip the promised second pass. Only the first one was heard.
        g.tick(101.16, .01, "test", s, 6.)
        self.assertEqual(c.stage[14], TOGETHER)
        self.assertEqual(c.visits, {1: LISTEN})

    def test_arrival_after_practice_rewind_preserves_earlier_visits(self):
        g, s = self.game, song(n=1200)
        hook = (60, 64, 67, 62)
        old = phrases((3.2, 1, hook), (7.2, 1, hook))
        new = phrases((.5, 2, hook), (3.2, 2, hook), (7.2, 2, hook))
        with patch("wled_audio.game.build_chart", side_effect=[old, new]):
            g.tick(100., .01, "test", s, 0.)
            g.tick(104.12, .1, "test", s, 4.12)
            g.tick(104.13, .01, "test", s, 0.)
            s.timeline = Timeline(s, {})
            g.tick(104.14, .01, "test", s, .01)
        self.assertEqual(g.chart.visits, {1: LISTEN})
        self.assertEqual(g.chart.stage[0], TOGETHER)
        self.assertAlmostEqual(g.chart.t[0], .5)
