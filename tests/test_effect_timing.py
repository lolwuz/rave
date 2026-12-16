"""LED timing with mapped lookahead and percussion arriving between beats."""
import unittest

from wled_audio.analysis import Features
from wled_audio.effects import Converge, Fireworks
from wled_audio.palettes import PALETTES


class EffectTimingTests(unittest.TestCase):
    def setUp(self):
        self.fx = Fireworks(64)

    def frame(self, dt=1 / 60, learned=True, **events):
        f = Features(silent=False, learned=learned, beat_lock=True, bpm=120, **events)
        return self.fx.render(f, dt, PALETTES["neon"], {"shift": 0.0})

    def test_fast_roll_responds_without_a_prediction_window(self):
        # Every snare is less than the 200 ms minimum flight time away.
        for i in range(40):
            self.frame(snare=i % 10 == 0, snare_in=(10 - i % 10) / 60)
            if i % 10 == 0:
                self.assertEqual(len(self.fx.rockets), 1)
            if i % 10 == 8:
                self.assertFalse(self.fx.rockets)
                self.assertTrue(len(self.fx.sparks))

    def test_predicted_snare_bursts_on_time_without_relaunching(self):
        for i in range(18):
            self.frame(snare_in=(18 - i) / 60)
            self.assertEqual(len(self.fx.rockets), 1)
            self.assertFalse(len(self.fx.sparks))
        self.frame(snare=True, beat=True, bar_beat=2)
        self.assertTrue(len(self.fx.sparks))
        self.assertFalse(self.fx.rockets)

    def test_snare_at_cue_entry_and_next_prediction_both_land(self):
        # Fireworks starts on an unanticipated hit, with another one visible.
        self.frame(snare=True, snare_in=0.4)
        self.assertEqual(len(self.fx.rockets), 1)
        for i in range(1, 24):
            self.frame(snare_in=(24 - i) / 60)
        self.assertTrue(len(self.fx.sparks))
        self.assertEqual(len(self.fx.rockets), 1)
        self.frame(snare=True)
        self.assertFalse(self.fx.rockets)

    def test_full_rack_does_not_consume_a_prediction(self):
        self.fx.rockets = [[0.0, 0.5, 0.3, 0.0, 0.06] for _ in range(3)]
        for i in range(6):
            self.frame(snare_in=0.4 - i / 60)
        self.assertEqual(len(self.fx.rockets), 1)

    def test_live_snare_and_beat_fallback(self):
        self.frame(learned=False, snare=True)
        self.assertEqual(len(self.fx.rockets), 1)
        self.frame(learned=False, beat=True, bar_beat=2)
        self.assertEqual(len(self.fx.rockets), 2)

    def test_converge_responds_to_offbeat_kick_with_another_kick_ahead(self):
        self.fx = Converge(64)
        image = self.frame(kick=True, kick_strength=0.92, beat_phase=0.45, kick_in=0.23)
        self.assertGreater(image[31:33].max(), 0.5)
