"""Ground truth for hook choice, actual note timing and difficulty reductions."""
import unittest
from unittest.mock import Mock, patch

import numpy as np

from tests.test_play_along import song
from tests.test_song_leads import tone
from wled_audio.game import DIFF_KEYS, Game, HELD, build_chart
from wled_audio.musical_timeline import Timeline
from wled_audio.song_leads import extract


def phrase(pitches, start, step=.3, confidence=.76, label="", length=None):
    return [dict(start=start + i*step, end=start + i*step + (length or step-.03),
                 midi=midi, confidence=confidence, label=label) for i, midi in enumerate(pitches)]


class HookTests(unittest.TestCase):
    def test_returning_hook_beats_louder_competing_lines_and_stationary_bass(self):
        line = [60, 62, 65, 64]
        for backing in ([52]*8, [69, 70, 69, 67, 71, 74, 72, 72]):
            with self.subTest(backing=backing):
                s = song([(13, 114, 81), (290, 385, 75)], pos0=3.45)
                notes = (phrase(line, .13) + phrase(line, 2.90, .31)
                         + phrase(backing[:4], .13, confidence=.91) + phrase(backing[4:], 2.90, .31, .91))
                s.timeline = Timeline(s, dict(notes=notes))
                chart = build_chart(s, mode="along")
                np.testing.assert_array_equal(chart.pitch, line*2)
                np.testing.assert_allclose(chart.t - s.pos0, [.13, .43, .73, 1.03, 2.9, 3.21, 3.52, 3.83])
                np.testing.assert_array_equal(chart.lane[:4], chart.lane[4:])
                self.assertEqual(len(chart.riffs), 2)

    def test_voice_over_quick_backing_then_an_instrumental_reply(self):
        s = song()
        vocal, riff = [60, 62, 65, 64], [71, 72, 74, 72]
        notes = phrase(vocal, 0, .4, .85, "vocal") + phrase(riff*4, 0, .2, .9, "instrumental")
        s.timeline = Timeline(s, dict(melody=notes, voices=[
            dict(start=0, end=1.6, label="Vocal"), dict(start=1.6, end=4, label="Instrumental")]))
        chart = build_chart(s, mode="along")
        np.testing.assert_array_equal(chart.pitch, vocal + riff*2)
        np.testing.assert_allclose(chart.t, [.0, .4, .8, 1.2, *np.arange(1.6, 3.2, .2)])

    def test_from_waveforms_to_four_pads_preserves_swing_rests_and_held_tones(self):
        s = song(pos0=7.)
        sung = [(None, .23), (62, .26), (65, .34), (67, .21), (65, .68)]
        answer = [(72, .22), (74, .22), (76, .35), (77, .44)]
        vocal = np.concatenate([tone(m, d, vibrato=.45, harmonics=(.4, 1., .3)) for m, d in sung])
        lead = np.concatenate([tone(m, d) for m, d in answer])
        parts = dict(vocals=np.pad(vocal, (0, 64000-len(vocal))),
                     other=np.pad(lead, (40000, 64000-40000-len(lead))))
        s.timeline = Timeline(s, dict(melody=extract(parts, 16000)))
        chart = build_chart(s, mode="along")
        np.testing.assert_array_equal(chart.pitch, [62, 65, 67, 65, 72, 74, 76, 77])
        np.testing.assert_allclose(chart.t - 7., [.23, .49, .83, 1.04, 2.5, 2.72, 2.94, 3.29], atol=.02)
        self.assertAlmostEqual(chart.dur[3], .68, delta=.02)
        for t, lane, m in zip(chart.t, chart.lane, chart.pitch):
            self.assertEqual(chart.pad_map.at(t)[lane], m)

    def test_no_phantom_chorus_during_silence_or_missing_recording(self):
        s = song([(230, 350, 60)])
        riff = phrase([60, 62, 65, 64], .1, confidence=.88)
        s.timeline = Timeline(s, dict(notes=riff + phrase([60, 62, 65, 64], 2.3),
                                      voices=[dict(start=2., end=8., label="Silence")]))
        for diff in DIFF_KEYS:
            c = build_chart(s, diff, mode="along")
            self.assertTrue(len(c.t) and max(c.t) < 2.)
            self.assertFalse(c.riffs)
        s.timeline = Timeline(s, dict(voices=[dict(start=0, end=8, label="Silence")]))
        self.assertFalse(len(build_chart(s, mode="along").t))

    def test_fewer_attacks_preserve_timing_and_a_clean_return(self):
        s = song()
        line = [60, 62, 65, 64]
        notes = phrase(line, .15, .46, .95, "instrumental", .2)
        notes += phrase(line, 3.15, .46, .95, "instrumental", .2)
        notes += phrase([63], 3.84, .2, .72, "instrumental", .14)
        s.timeline = Timeline(s, dict(melody=notes))
        normal, hard = [build_chart(s, d, "along") for d in ("normal", "hard")]
        self.assertIn(3.84, hard.t)
        np.testing.assert_array_equal(normal.pitch, line*2)
        self.assertTrue(set(normal.t).issubset(hard.t))
        self.assertEqual(len(normal.riffs), 2)

    def test_final_hold_is_possible_before_song_end(self):
        s = song([(680, 800, 67)])
        with patch.object(Game, "_recover_volume", staticmethod(lambda: None)):
            g = Game(settings=dict(game_mode="along", game_autoplay=True, game_sound="off"), scores=Mock())
        g.start()
        g.tick(0., .01, "test", s, 0.)
        played = g.chart
        with patch.object(g, "_set_volume"):
            for frame in range(1, 481):
                g.tick(frame / 60, 1 / 60, "test", s, frame / 60)
        self.assertTrue(g._ended)
        self.assertEqual(played.hold[-1], HELD)
