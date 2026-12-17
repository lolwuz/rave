"""Audio-time checks for the score, independent of any GPU or music player."""
import unittest

import numpy as np

from wled_audio.analysis import Features
from wled_audio.vis_controller import auto_look
from wled_audio.visual_score import VisualScore
from wled_audio.visualizer import LOOK_KEYS, VisState


class VisualScoreTests(unittest.TestCase):
    def setUp(self):
        self.score = VisualScore()

    def play(self, frames=1, role="verse", audible=True, **kwargs):
        feature = Features(silent=not audible, **kwargs)
        for _ in range(frames):
            self.score.step(feature, 1 / 60, audible, 112, role, False, 0.)
        dest = np.zeros(32)
        self.score.write(dest)
        return dest

    def test_held_note_releases_attack_and_leaves_a_moving_trace(self):
        low = self.play(90, lead_note=58., lead_conf=.96)
        self.assertLess(low[3], .001)
        self.assertLess(low[16], -.5)
        new = self.play(1, lead_note=75., lead_conf=.96)
        self.assertGreater(new[2], .8)
        self.assertGreater(new[3], .9)
        high = self.play(23, lead_note=75., lead_conf=.96)
        self.assertGreater(high[17], .38)
        self.assertLess(high[22], -.5)
        self.assertLess(self.play(1, lead_note=69., lead_conf=.96)[2], -.6)
        self.assertLess(np.abs(self.play(135)[16:]).max(), .01)

    def test_chord_change_ignores_gain(self):
        c = np.eye(12, dtype=np.float32)[[0, 4, 7]].sum(axis=0)
        self.play(30, chroma=c)
        self.assertEqual(self.play(20, chroma=c * .31)[6], 0.)
        self.assertGreater(self.play(1, chroma=np.roll(c, 2))[6], .95)
        self.assertLess(self.play(60, chroma=np.roll(c, 2))[6], .12)

    def test_short_break_ignores_single_dips_and_recovers_on_a_drop(self):
        band = dict(bass=.65, mid=.61, treble=.53, level_db=-13.)
        pause = dict(bass=.05, mid=.61, treble=.31, level_db=-23.)
        self.play(260, **band)
        self.play(4, **pause)
        self.assertEqual(self.score.rest, 0.)
        self.play(3, **pause)
        self.assertGreater(self.score.rest, 0.)
        self.play(kick=True, **pause)
        self.assertEqual(self.score.rest, 0.)
        self.play(12, **band)
        self.play(15, bass=.1, mid=.61, treble=.53, level_db=-13.)
        self.assertEqual(self.score.rest, 0.)
        self.play(35, **band)
        self.play(12, **pause)
        self.assertEqual(self.score.rest, 1.)
        self.assertGreater(self.score.backing, .5)
        self.assertEqual(self.score.returning, 0.)
        # A louder vocal alone cannot reopen the full stage.
        self.play(6, bass=.1, mid=.81, treble=.51, level_db=-11., kick=True)
        self.assertEqual(self.score.rest, 1.)
        self.play(drop=True, **band)
        self.assertEqual(self.score.rest, 0.)
        self.play(13, bass=.06, treble=.07, level_db=-13.)
        self.assertEqual(self.score.rest, 1.)
        self.play(audible=False)
        self.assertEqual(self.score.rest, 0.)

    def test_two_quick_cuts_keep_the_pickup_between_them(self):
        band = dict(bass=.56, mid=.76, treble=.71, level_db=-10., volume=.9)
        # Neither cut lasts long enough to lose the backing. The bass
        # is still near its reference as the rest of the mix falls.
        dip = dict(bass=.42, mid=.34, treble=.23, level_db=-21., volume=.51)
        self.play(240, **band)
        for _ in range(2):
            self.play(3, **dip)
            self.assertEqual(self.score.rest, 0.)
            self.play(3, **dip)
            self.assertGreater(self.score.rest, .9)
            self.assertGreater(self.score.backing, .95)
            self.play(kick=True, **dip)
            self.assertEqual(self.score.rest, 0.)
            self.play(3, **band)
            self.assertEqual(self.score.returning, 0.)

    def test_quick_cut_needs_a_sustained_mix_and_multiple_registers(self):
        dip = dict(bass=.42, mid=.34, treble=.23, level_db=-21., volume=.51)
        self.play(240, bass=.56, mid=.56, treble=.56, level_db=-10., volume=.55)
        self.play(7, **dip)
        self.assertEqual(self.score.rest, 0.)
        band = dict(bass=.56, mid=.76, treble=.71, level_db=-10., volume=.9)
        self.play(240, **band)
        self.play(7, **dict(dip, mid=.65))
        self.assertEqual(self.score.rest, 0.)
        self.play(240, **band)
        self.play(7, **dict(dip, level_db=-12.))
        self.assertEqual(self.score.rest, 0.)
        self.play(240, **band)
        self.play(7, **dip)
        self.assertGreater(self.score.rest, .9)
        self.play(audible=False)
        self.play(1, **dip)
        self.assertEqual(self.score.rest, 0.)

    def test_return_needs_a_sustained_hole_and_fires_once(self):
        backing = dict(bass=.56, treble=.53, mid=.51)
        self.assertEqual(self.play(300, **backing)[5], 0.)
        self.play(14, mid=.54)
        self.assertEqual(self.play(80, **backing)[5], 0.)
        exposed = self.play(90, mid=.54)
        self.assertLess(exposed[4], .05)
        self.assertGreater(exposed[13], .52)
        self.assertGreater(self.play(5, **backing)[5], .85)
        self.assertLess(self.play(130, **backing)[5], .04)

    def test_sustained_hum_never_triggers_a_return_as_reference_decays(self):
        self.play(350, bass=.65, treble=.53)
        for _ in range(50):
            self.assertEqual(self.play(20, bass=.14, treble=.01, mid=.42)[5], 0.)
        self.assertGreater(self.play(6, bass=.59)[5], .80)

    def test_drop_consumes_an_armed_bass_return(self):
        self.play(350, bass=.61, treble=.53)
        self.play(75, mid=.5)
        self.assertEqual(self.play(drop=True)[5], 1.)
        self.play(7, mid=.42)
        self.assertLess(self.play(6, bass=.58, treble=.6)[5], .73)

    def test_bass_light_music_does_not_continuously_retrigger(self):
        settled = self.play(400, bass=.1, treble=.18, mid=.64)
        self.assertGreater(settled[4], .95)
        self.assertEqual(settled[5], 0.)
        self.assertEqual(self.play(5, bass=.6)[5], 0.)

    def test_silence_clears_the_line_and_disarms_the_return(self):
        self.play(350, bass=.8, treble=.63)
        self.play(60, mid=.5, lead_note=76., lead_conf=.82)
        self.assertFalse(self.play(audible=False).any())
        first = self.play(3, bass=.76, treble=.53)
        self.assertFalse(first[16:].any())
        self.assertEqual(first[5], 0.)

    def test_only_a_trusted_grid_anticipates_a_mapped_opening(self):
        cue = dict(next_role="chorus", part_left=.16, learned=True)
        self.assertEqual(self.play(22, **cue)[7], 0.)
        self.assertGreater(self.play(22, mapped_grid=True, **cue)[7], .88)
        self.assertLess(self.play(22, role="chorus", mapped_grid=True, **cue)[7], .04)

    def test_mapped_reprise_has_the_same_shape_and_a_wider_opening(self):
        first = self.play(100, learned=True, movement=1, movement_visit=1)
        other = self.play(100, learned=True, movement=2, movement_visit=1)
        self.assertGreater(abs(other[8] - first[8]), .3)
        reprise = self.play(120, learned=True, movement=1, movement_visit=2)
        self.assertAlmostEqual(first[8], reprise[8], places=2)
        self.assertGreater(reprise[11], first[11] + .1)
        self.assertGreater(self.play(120, learned=True, movement=1, movement_visit=3)[9], .98)

    def test_recognises_transposed_figures_at_a_different_tempo(self):
        for note in (62, 65, 69, 67, 65):
            self.play(15, lead_note=note, lead_conf=.84)
        self.assertEqual(self.score.reprise, 0.)
        for note in (69, 72, 76, 74, 72):
            self.play(12, lead_note=note, lead_conf=.84)
        self.assertGreater(self.score.reprise, .31)
        self.assertLess(self.play(240)[9], .01)

    def test_ostinato_on_two_notes_does_not_inflate_the_show(self):
        for note in (62, 65) * 10:
            self.play(15, lead_note=note, lead_conf=.84)
        self.assertEqual(self.score.reprise, 0.)

    def test_score_is_shared_by_displays_and_clears_on_seek(self):
        st = VisState()
        leds = np.full((60, 3), 140, np.uint8)
        f = Features(silent=False, lead_note=74., lead_conf=.9)
        for i in range(90):
            st.push(1 + i / 60, leds, None, f, 0.)

        def display(key):
            raw = st.uniforms(st.fed, 1 / 60, (800, 450), (400, 225), LOOK_KEYS.index(key), False, 1, 1, False)
            return np.frombuffer(raw, np.float32)[292:324]

        trace = display("afterimage")
        self.assertGreater(trace[-2], .25)
        np.testing.assert_array_equal(trace, display("nebula"))
        st.push(st.fed + .02, leds, None, Features(silent=False, beat_count=90), 0.)
        self.assertFalse(display("tunnel")[16:].any())
        st.push(st.fed + .02, leds, None, f, 0., {"music": False})
        self.assertFalse(display("tunnel").any())

    def test_rock_choruses_vary_between_songs(self):
        st = VisState()
        st.genre = "rock"
        cast = set()
        for seed in range(24):
            st.seed = seed
            cast.add(auto_look(st, "chorus"))
            self.assertEqual(len({auto_look(st, k) for k in ("verse", "chorus", "drop", "intro")}), 4)
        self.assertIn("afterimage", cast)
        self.assertGreaterEqual(len(cast), 3)
