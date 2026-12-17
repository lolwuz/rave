"""What reaches the effects when a real input and a saved show disagree."""
import unittest

import numpy as np

from tests.test_recognition import SR, analyze, song_data, track
from wled_audio.analysis import Analyzer, Features
from wled_audio.effects import build_progress
from wled_audio.learn import SongLearner, SongSync
from wled_audio.preview import PreviewSong


class LiveCueTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.recording = analyze(track(1))

    def setUp(self):
        data = song_data(self.recording)
        data["arrays"]["flags"] = np.zeros(self.recording.n, np.uint8)
        self.song = PreviewSong(data, {})
        self.song.set_pos0(0)
        self.learner = SongLearner()
        self.learner.rebind(Analyzer(SR))
        self.learner.preview = self.song
        self.sync = self.learner.preview_sync = SongSync(self.song)
        self.sync.set_media(0., 0., True)

    def frame(self, t, *, lead=0., confirm=True, silent=False, **kw):
        if confirm:
            self.sync.confirmed_at = t
        return self.learner.features(Features(t=t, silent=silent, **kw), t, .01, lead)

    def test_player_clock_alone_does_not_replace_live_events(self):
        self.assertTrue(self.sync.locked)
        for t in (4., 7.99, 8.):
            f = self.frame(t, confirm=False, kick=True, beat=True, section="normal")
            self.assertTrue(f.kick and f.pulse)
            self.assertFalse(f.learned or f.drop)
            self.assertEqual(f.drop_in, -1.)
        self.assertTrue(self.frame(9.).learned)
        self.assertFalse(self.frame(11., confirm=False).learned)
        self.sync.pending = 1.
        self.assertFalse(self.frame(12.).learned)
        self.sync.pending = None
        self.sync.set_media(12.01, 7.99, True)   # seek straight back into the drop
        self.assertFalse(self.frame(12.02, confirm=False).learned)

    def test_map_guides_build_while_live_spectrum_and_fill_drive_the_frame(self):
        bands = np.linspace(0, 1, self.song.bands.shape[1])
        f = self.frame(6.23, onset=True, kick=True, snare=True, hihat=True,
                       kick_strength=.93, onset_strength=.88, pan=-.6, intensity=.8,
                       volume=.72, bass=.83, bands=bands, bands_fast=bands[::-1])
        self.assertTrue(f.learned and f.mapped_grid)
        self.assertEqual((f.role, f.next_role), ("build", "drop"))
        self.assertAlmostEqual(f.drop_in, 1.77)
        self.assertTrue(f.onset and f.kick and f.snare and f.hihat)
        self.assertEqual((f.kick_strength, f.onset_strength, f.pan, f.intensity), (.93, .88, -.6, .8))
        self.assertEqual((f.volume, f.bass), (.72, .83))
        np.testing.assert_array_equal(f.bands, bands)
        np.testing.assert_array_equal(f.bands_fast, bands[::-1])
        quiet = self.frame(8., silent=True)
        self.assertTrue(quiet.silent)
        self.assertFalse(quiet.drop or quiet.beat or quiet.learned)

    def test_anticipate_once_and_let_the_next_fill_through(self):
        self.song.flags[[500, 550, 575, 600, 650]] = 6
        first = self.frame(5.01, lead=.025, kick=True, snare=True)
        self.assertTrue(first.kick and first.snare)
        self.assertEqual(first.kick_lead, 0.)
        predicted = self.frame(5.48, lead=.025)
        self.assertTrue(predicted.kick and predicted.snare)
        self.assertAlmostEqual(predicted.kick_lead, .02)
        heard = self.frame(5.52, lead=.025, kick=True, snare=True, hihat=True)
        self.assertFalse(heard.kick or heard.snare)
        self.assertTrue(heard.hihat)
        self.assertFalse(self.frame(5.73, lead=.025).kick)  # let the player swing
        self.assertTrue(self.frame(5.78, lead=.025, kick=True).kick)
        self.assertTrue(self.frame(5.98, lead=.025).kick)
        self.frame(6.09, lead=.025)  # forecast had no live counterpart
        self.assertFalse(self.frame(6.48, lead=.025).kick)
        self.assertTrue(self.frame(6.53, lead=.025, kick=True).kick)

    def test_beats_outside_a_usable_grid_stay_live(self):
        self.song.beats = np.array([3., 3.5, 7.5, 8.5, 9.5])
        for t in (2., 4., 8., 10.):
            f = self.frame(t, beat=True, beat_lock=True, beat_count=22, bpm=120.)
            self.assertTrue(f.learned and f.pulse)
            self.assertFalse(f.mapped_grid)
            self.assertEqual((f.bpm, f.beat_count), (120., 22))
        f = self.frame(10.3, beat_lock=False, kick=True)
        self.assertTrue(f.pulse)

    def test_live_build_and_early_release_supersede_the_map_once(self):
        self.song.sections = [(0., 8., "verse"), (8., 16., "drop")]
        f = self.frame(3., section="build", section_age=2.)
        self.assertEqual((f.role, f.part_left), ("build", -1.))
        self.assertGreater(build_progress(f), .3)
        f = self.frame(7.7, drop=True, kick=True, section="drop")
        self.assertTrue(f.drop)
        self.assertEqual((f.role, f.drop_in), ("drop", -1.))
        for t in (7.8, 8., 8.1):
            f = self.frame(t, section="drop", section_age=t - 7.7)
            self.assertEqual(f.role, "drop")
            self.assertFalse(f.drop)

    def test_unsupported_early_cue_waits_for_bass_return(self):
        for t in (7.95, 8., 8.25):
            f = self.frame(t, section="build", section_age=t - 5)
            self.assertFalse(f.drop)
            self.assertEqual((f.role, f.drop_in), ("build", -1.))
        f = self.frame(8.5, kick=True, drop=True, section="drop")
        self.assertTrue(f.drop)
        self.assertEqual(f.role, "drop")

    def test_confirmed_drop_gets_lead_and_no_second_flash(self):
        self.song.flags[802] = 2
        f = self.frame(7.95, lead=.025, section="build")
        self.assertAlmostEqual(f.drop_in, .025)
        self.assertTrue(self.frame(7.98, lead=.025, section="build").drop)
        f = self.frame(8.03, lead=.025, section="drop", drop=True, kick=True)
        self.assertFalse(f.drop)
        self.assertTrue(f.kick)
        self.assertEqual(f.role, "drop")

    def test_early_kick_and_on_beat_snare_confirm_one_release(self):
        # A kick starts 70 ms before the mapped beat. Its bass peaks
        # together with an onset and a snare 10 ms before the beat.
        self.song.flags[793], self.song.flags[799] = 2, 1 | 4
        build = self.frame(7.7, lead=.025, section="breakdown")
        self.assertAlmostEqual(build.drop_in, .275)
        early = self.frame(7.945, lead=.025, section="breakdown", kick=True)
        self.assertTrue(early.kick)
        self.assertFalse(early.drop)
        release = self.frame(7.98, lead=.025, section="breakdown")
        self.assertTrue(release.drop)
        self.assertEqual(release.role, "drop")
        self.assertFalse(self.frame(8.03, lead=.025, section="drop", drop=True).drop)

    def test_early_kick_requires_an_on_beat_snare_attack(self):
        for kick, hit, bits in ((793, 799, 1), (793, 799, 4), (793, 799, 1 | 8),
                                (793, 794, 1 | 4), (785, 799, 1 | 4)):
            with self.subTest(kick=kick, hit=hit, bits=bits):
                self.song.flags.fill(0)
                self.song.flags[kick], self.song.flags[hit] = 2, bits
                self.assertEqual(self.frame(7.95, section="build").drop_in, -1.)
        self.song.flags.fill(0)
        self.song.flags[793], self.song.flags[799] = 2, 1 | 4
        self.song.beats += .12
        self.assertFalse(self.frame(8., section="build").drop)

    def test_corroborated_drop_stays_dark_in_silence(self):
        self.song.flags[793], self.song.flags[799] = 2, 1 | 4
        self.frame(7.95, kick=True, section="build")
        silent = self.frame(8., silent=True, section="build")
        self.assertFalse(silent.drop or silent.learned)
        self.assertFalse(self.frame(8.1, section="normal").drop)
