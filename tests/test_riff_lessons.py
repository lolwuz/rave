"""Play Along's recurring riffs, from the recorded lead to the guide and score."""
import unittest
from unittest.mock import Mock, patch

import numpy as np

from tests.test_play_along import song
from wled_audio.game import (FREESTYLE, LEAD, LISTEN, MISSED, PERFECT, SKIPPED,
                             TOGETHER, Game, build_chart)
from wled_audio.game_sound import GameSound


def hook(repeats=4):
    """The two-bar prototype at 96 BPM. Leave a space before landing back on A."""
    events = []
    for k in range(repeats):
        for beat, length, pitch in [(.5, .33, 57), (1, .32, 60), (1.5, 1.5, 67), (3.5, .37, 64), (6, 1.35, 57)]:
            start = (8 * k + beat) * 62.5
            events.append((round(start), round(start + length * 62.5), pitch))
    return song(events, n=500 * repeats)


class RiffTests(unittest.TestCase):
    def test_prototype_hook_keeps_landing_after_a_rest(self):
        for diff in ("easy", "normal", "hard"):
            c = build_chart(hook(5), diff, "along")
            self.assertEqual([(r.first, r.stop, r.number) for r in c.riffs],
                             [(i, i + 5, 1) for i in range(0, 25, 5)])
            np.testing.assert_array_equal(c.lane, [0, 1, 3, 2, 0] * 5)
            c.plan_lessons(0, True)
            np.testing.assert_array_equal(c.stage, np.repeat([LISTEN, TOGETHER, LEAD, FREESTYLE, FREESTYLE], 5))
            np.testing.assert_array_equal(c.optional[15:20], [True, True, True, True, False])
            self.assertEqual(c.dur[0], 0.)
            self.assertAlmostEqual(c.pad_map.gates[0], .21)

    def test_immediate_repeats_are_not_combined_into_longer_riffs(self):
        notes = [59, 66, 62, 64] * 4
        s = song([(20*i, 20*i + 18, p) for i, p in enumerate(notes)])
        c = build_chart(s, mode="along")
        self.assertEqual([r.first for r in c.riffs], [0, 4, 8, 12])
        self.assertEqual({r.number for r in c.riffs}, {1})

    def test_interleaved_riffs_have_independent_progress_and_new_endings_stay_guided(self):
        parts = [[60, 62, 64, 67, 66], [74, 71, 63, 64, 65], [63, 65, 67, 70, 62], [74, 71, 63, 64, 72]]
        events = []
        for k, line in enumerate(parts):
            for j, m in enumerate(line):
                start = k * 400 + j * (30 + k)
                events.append((start, start + 20, m))
        s = song(events, n=1500)
        c = build_chart(s, mode="along")
        c.plan_lessons(0, True)
        self.assertEqual([r.number for r in c.riffs], [1, 2, 1, 2])
        np.testing.assert_array_equal(c.stage, ([LISTEN] * 4 + [0]) * 2 + ([TOGETHER] * 4 + [0]) * 2)
        np.testing.assert_array_equal(c.lane[:4], c.lane[10:14])
        self.assertFalse(c.optional[4::5].any())

    def test_different_rhythm_and_constant_note_are_not_repeated_riffs(self):
        s = song([(a, a + 18, m) for a, m in zip([20, 50, 80, 110, 340, 361, 384, 440], [57, 60, 69, 64] * 2)])
        self.assertFalse(build_chart(s, mode="along").riffs)
        s = song([(a, a + 18, 60) for a in range(0, 600, 40)])
        self.assertFalse(build_chart(s, mode="along").riffs)


class LessonPlaybackTests(unittest.TestCase):
    def setUp(self):
        with patch.object(Game, "_recover_volume", staticmethod(lambda: None)):
            self.g = Game(settings={"game_sound": "off", "game_mode": "along"}, scores=Mock())
        self.g.start()
        self.g.sound = Mock(spec=GameSound)
        self.g.s["game_sound"] = "keys"
        self.s = hook()
        self.clock = 0.
        self.g.tick(self.clock, 0., "test", self.s, 0.)
        self.p = self.g.players[0]
        self.c = self.g.chart

    def advance(self, end, play=()):
        """Step in song time with optional real input events at selected notes."""
        for hop in range(round(self.clock * 100) + 1, round(end * 100) + 1):
            self.clock = hop / 100
            for i in play:
                if hop == round(self.c.t[i] * 100):
                    self.g.press(int(self.c.lane[i]), stamp=self.clock)
                if hop == round((self.c.t[i] + max(.1, self.c.dur[i])) * 100):
                    self.g.release(int(self.c.lane[i]), stamp=self.clock)
            self.g.tick(self.clock, .01, "test", self.s, self.clock)

    def test_all_four_passes_guide_without_padding_the_score(self):
        g = self.g
        self.assertEqual(g.lesson(0.), (self.c.riffs[0], LISTEN, True))
        self.advance(4.9, play=range(5))
        self.assertEqual(self.p.counts[PERFECT], 0)
        self.assertEqual(self.p.score, 0)
        self.assertEqual(self.p.meter, 0.)
        self.assertFalse(g._errs)
        self.assertTrue((self.c.state[:5] == SKIPPED).all())
        self.assertEqual(g.lesson(5.4), (self.c.riffs[1], TOGETHER, False))
        self.advance(15., play=range(5, 15))
        self.assertEqual(self.p.counts[PERFECT], 10)
        self.assertEqual(g.lesson(11.), (self.c.riffs[2], LEAD, False))
        self.assertEqual(g.lesson(15.5), (self.c.riffs[3], FREESTYLE, False))
        self.advance(19.8, play=[15, 17, 19])
        self.assertEqual(self.p.combo, 11)
        self.assertEqual(self.p.counts[MISSED], 0)
        self.assertEqual(self.p.holds_all, 5)
        self.assertTrue((self.c.state[15:19] == SKIPPED).all())
        guide = [a for a in g.sound.note.call_args_list if a.kwargs["key"][0] == "guide"]
        self.assertEqual([a.args[1] for a in guide], [57, 60, 67, 64, 57] * 2)
        self.assertTrue(all(a.kwargs["gain"] > b.kwargs["gain"] for a, b in zip(guide, guide[5:])))
        self.advance(20.)
        result = g.result["players"][0]
        self.assertEqual((result["notes"], result["acc"], result["whole"]), (11, 1., True))
        self.assertEqual(g.scores.put.call_args.args[1], "along_teach")

    def test_listen_and_freestyle_never_miss_but_landing_does(self):
        self.advance(19.5)
        self.assertEqual(self.p.counts[MISSED], 11)
        self.assertEqual(self.c.state[-1], MISSED)
        self.assertEqual(self.p.holds_all, 5)
        self.assertEqual(self.p.score, 0)

    def test_guide_releases_its_own_note_while_a_player_holds_the_same_pad(self):
        g = self.g
        self.advance(.35)
        self.assertGreater(self.p.flash[0], 0.)
        self.assertAlmostEqual(self.p.guide_until[0], .52)
        g.press(0)
        g.sound.release.reset_mock()
        self.advance(.55)
        g.sound.release.assert_called_once_with(("guide", 0))
        g.release(0)
        g.sound.release.assert_called_with((0, 0))
        self.advance(1.0)
        g.tick(1.01, .01, "test", self.s, None)
        self.assertIsNone(g.lesson(1.))
        g.sound.release.assert_called_with(("guide", 3))

    def test_late_join_seeks_and_loop_count_only_complete_visits(self):
        g = self.g
        g.tick(.01, .01, "test", self.s, 10.)
        self.assertEqual(g.lesson(10.2), (self.c.riffs[2], LISTEN, True))
        self.assertEqual(self.c.stage[15], TOGETHER)
        g.tick(.02, .01, "test", self.s, 15.)  # the previous riff was skipped
        self.assertEqual(g.lesson(15.5), (self.c.riffs[3], LISTEN, False))
        for i in range(1, 430):
            g.tick(.02 + i/100, .01, "test", self.s, 15. + i/100)
        self.assertEqual(self.c.visits, {1: LISTEN})
        g.tick(4.32, .01, "test", self.s, 0.)
        self.assertEqual(g.lesson(.4), (self.c.riffs[0], TOGETHER, False))
        self.assertTrue(self.p.practice_run)
        self.assertFalse(self.c.fresh().visits)

    def test_teaching_off_and_autoplay_use_full_chart_without_a_second_voice(self):
        g = self.g
        g.s["game_teach"] = False
        self.advance(4.7, play=range(5))
        self.assertEqual(g.score_mode, "along")
        self.assertEqual(self.p.counts[PERFECT], 5)
        self.assertIsNone(g.lesson(.5))
        g.s.update(game_teach=True, game_autoplay=True)
        self.advance(19.8)
        self.assertEqual(self.p.counts[PERFECT], 20)
        self.assertFalse(g.teaching)
        self.assertEqual(g.sound.note.call_count, 20)
        g.s["game_autoplay"] = False
        self.advance(20.)
        self.assertTrue(g.result["practice"])
        g.scores.put.assert_not_called()

    def test_disabling_mid_note_never_turns_a_demo_into_a_miss(self):
        self.advance(.35)
        self.g.s["game_teach"] = False
        self.advance(.57)
        self.assertEqual(self.p.counts[MISSED], 0)
        self.assertEqual(self.c.state[0], SKIPPED)
        self.assertTrue(self.p.practice_run)
        self.assertIsNone(self.g.lesson(.57))
        self.g.sound.release.assert_called_with(("guide", 0))

    def test_muted_guide_still_lights_pads_and_calibration_suspends_it(self):
        self.g.s["game_sound"] = "off"
        self.advance(.4)
        self.g.sound.note.assert_not_called()
        self.assertGreater(self.p.flash[0], 0.)
        self.g.calibrate()
        self.g.s["game_sound"] = "auto"
        self.advance(3.)
        self.assertIsNone(self.g.lesson(3.))
        self.g.sound.note.assert_not_called()
        self.g.calibrate(False)
        self.assertEqual(self.g.lesson(5.4), (self.c.riffs[1], LISTEN, False))

    def test_long_demo_lights_the_strip_without_a_working_instrument(self):
        self.g.sound.note.side_effect = RuntimeError("patch unavailable")
        self.advance(1.7)
        self.assertGreaterEqual(self.p.flash[3], .55)
        self.assertEqual(self.p.holds_all, 0)
        self.assertEqual(self.p.score, 0)
        self.advance(2.15)
        self.assertLess(self.p.flash[3], .3)

    def test_actual_synth_keeps_player_and_guide_independent(self):
        g = self.g
        g.sound = GameSound(device=False)
        self.advance(.35)
        self.assertGreater(abs(g.sound.mix(2048)).max(), .01)
        g.press(0)
        self.advance(.61)
        self.assertGreater(abs(g.sound.mix(4096)[-512:]).max(), .01)
        g.release(0)
        self.assertFalse(g.sound.mix(4096)[-512:].any())
