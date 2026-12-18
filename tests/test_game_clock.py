"""Exercise the playback clock independently of the song analysis and devices."""
import unittest
from unittest.mock import Mock, patch

from tests.test_play_along import song
from wled_audio.game import Chart, Game, MISSED, PENDING, PERFECT, SKIPPED


class GameClockTests(unittest.TestCase):
    def setUp(self):
        self.song = song()
        with patch.object(Game, "_recover_volume", staticmethod(lambda: None)):
            self.game = Game(settings=dict(game_sound="off", game_duck=False), scores=Mock())

    def start(self, mode="pads"):
        g = self.game
        g.start(mode=mode)
        chart = Chart("test", "Test", "normal", [1.2, 2.4], [0, 1], [], self.song.end,
                      kind=[0, 1], mode=mode)
        with patch("wled_audio.game.build_chart", return_value=chart):
            g.tick(100., .01, "test", self.song, 0.)
        return g

    def test_press_sound_score_and_picture_agree_after_a_slow_frame(self):
        g = self.start("kit")
        g.s.update(game_offset_ms=40, game_sound="auto")
        g.sound = Mock()
        for i in range(1, 48):
            g.tick(100. + i / 50, .02, "test", self.song, i / 50)
        # A tap arrives during a 320 ms stall. The engine caps dt at 100 ms.
        self.assertAlmostEqual(g.time_at(101.24), 1.2)
        g.press(0, stamp=101.24)
        g.sound.drum.assert_called_once()
        g.tick(101.26, .1, "test", self.song, 1.26)
        self.assertEqual(g.chart.state[0], PERFECT)
        self.assertAlmostEqual(g.players[0].judge[-1], 0.)
        self.assertAlmostEqual(g.time_at(101.27), 1.23)

    def test_resume_uses_the_player_position_without_losing_the_next_note(self):
        g = self.start()
        for i in range(1, 50):
            g.tick(100. + i / 50, .02, "test", self.song, i / 50)
        g.tick(101., .02, "test", self.song, None)
        self.assertAlmostEqual(g.time_at(110.), .98)
        g.tick(110., .1, "test", self.song, 1.19)
        self.assertAlmostEqual(g.time_at(110.01), 1.2)
        g.press(0, stamp=110.01)
        g.tick(110.02, .02, "test", self.song, 1.21)
        self.assertEqual(g.chart.state[0], PERFECT)

    def test_long_frame_is_not_a_seek(self):
        g = self.start()
        self.assertLess(g.time_at(110.), .5)  # a frozen engine must not play through a whole song
        g.tick(100.7, .1, "test", self.song, .7)
        self.assertEqual(g.chart.state[0], PENDING)

    def test_audio_clock_correction_is_independent_of_tick_rate(self):
        readings = []
        for fps in (20, 60):
            g = self.start()
            for i in range(1, fps // 4 + 1):
                g.tick(100. + i / fps, 1 / fps, "test", self.song, i / fps + .03)
            readings.append(g.time_at(100.25))
        self.assertAlmostEqual(*readings)
        self.assertTrue(.25 < readings[0] < .28)

    def test_seek_during_pause_skips_notes_without_misses(self):
        g = self.start()
        g.tick(100.1, .1, "test", self.song, None)
        g.tick(108., .1, "test", self.song, 1.35)
        self.assertEqual(list(g.chart.state), [SKIPPED, PENDING])
        self.assertEqual(g.players[0].counts[MISSED], 0)

    def test_seek_uses_the_same_calibrated_reaction_window_as_the_display(self):
        g = self.start()
        g.s["game_offset_ms"] = 200
        g.tick(100.1, .1, "test", self.song, 1.5)
        # The second target is 1.1 seconds ahead on screen.
        self.assertEqual(list(g.chart.state), [SKIPPED, PENDING])

    def test_autoplay_releases_and_restarts_at_the_next_audible_note(self):
        for mode in ("pads", "kit"):
            with self.subTest(mode=mode):
                g = self.start(mode)
                g.s.update(game_autoplay=True, game_offset_ms=200)
                # The player has passed 2.4s, but the speaker has not.
                g.tick(100.01, .01, "test", self.song, 2.48)
                p = g.players[0]
                self.assertEqual((p.next_miss, p.auto_next), (1, 1))
                g.tick(100.14, .1, "test", self.song, 2.61)
                self.assertEqual(g.chart.state[1], PERFECT)
                self.assertGreater(p.auto_up[1], 0.)
                g.sound = Mock()
                g.tick(100.15, .01, "test", self.song, 1.35)
                g.sound.release.assert_any_call((0, 1))
                self.assertTrue(all(up < 0. for up in p.auto_up))
                g.tick(100.21, .06, "test", self.song, 1.41)
                self.assertEqual(g.chart.state[0], PERFECT)

    def test_repeat_restarts_the_same_song_after_results(self):
        for mode in ("pads", "kit"):
            with self.subTest(mode=mode):
                g = self.start(mode)
                g.tick(100.1, .1, "test", self.song, 7.9)
                self.assertTrue(g._ended)
                g.tick(100.2, .1, "test", self.song, 0.)
                self.assertFalse(g._ended)
                self.assertEqual(list(g.chart.state), [PENDING, PENDING])
