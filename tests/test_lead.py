"""Melodic cues from live audio and verified song maps."""
import unittest

import numpy as np

from tests.test_recognition import SR, analyze, song_data
from wled_audio.analysis import Analyzer, Features, TONE_DELAY
from wled_audio.learn import SongSync
from wled_audio.preview import PreviewSong


def sine(hz, seconds=.3, rate=SR):
    return np.float32(.3 * np.sin(2 * np.pi * hz * np.arange(round(seconds * rate)) / rate))


class LeadTests(unittest.TestCase):
    def test_live_without_recording_and_after_silence(self):
        for rate in (44100, SR):
            a = Analyzer(rate)
            for hz, note in ((196, 55), (440, 69), (523.25, 72), (880, 81)):
                a.feed(sine(hz, rate=rate))
                f = a.snapshot()
                self.assertEqual(f.lead_note, note)
                self.assertGreater(f.lead_conf, .85)
            self.assertFalse(a.tone_log)
            a.feed(np.zeros(rate // 10, np.float32))
            f = a.snapshot()
            self.assertFalse(f.silent)  # beat tracker still coasting between hits
            self.assertEqual((f.lead_note, f.lead_conf), (0., 0.))
            a.feed(sine(440, rate=rate))
            a.new_song()
            self.assertEqual(a.snapshot().lead_note, 0.)

    def test_bass_sweep_noise_equal_chord_and_out_of_range_tone_have_no_lead(self):
        t = np.arange(round(SR * .3)) / SR
        kick = np.exp(-25 * t) * np.sin(2 * np.pi * 60 * t - 15 * np.exp(-t * 60))
        noise = np.random.default_rng(42).normal(0., .1, len(t))
        for audio in (kick, noise, sine(440) + sine(523.25), sine(185), sine(1890)):
            a = Analyzer(SR)
            for chunk in np.split(np.float32(audio), 15):
                a.feed(chunk)
                f = a.snapshot()
                self.assertEqual((f.lead_note, f.lead_conf), (0., 0.))

    def test_short_octave_accent_does_not_move_the_line(self):
        a = Analyzer(SR)
        a.feed(sine(440))
        for chunk in np.split(np.concatenate((sine(880, .06), sine(440))), 18):
            a.feed(chunk)
            self.assertEqual(a.snapshot().lead_note, 69)
        a.feed(sine(880))
        self.assertEqual(a.snapshot().lead_note, 81)

    def test_lead_can_move_over_a_constant_chord_bass_and_drums(self):
        a = Analyzer(SR)
        t = np.arange(round(.3 * SR)) / SR
        chord = .09 * (sine(261.6) + sine(329.6) + sine(392))
        drums = np.exp(-t * 25) * np.sin(2 * np.pi * 60 * t - 15 * np.exp(-t * 60))
        backing = np.float32(chord + sine(110) + .4 * drums)
        for hz, note in ((294, 62), (440, 69), (523.25, 72), (392, 67)):
            audio = backing + .35 * (sine(hz) + .45 * sine(2 * hz))
            a.feed(audio[:round(.16 * SR)])
            self.assertEqual(a.snapshot().lead_note, note)
            a.feed(audio[round(.16 * SR):])

    def test_learning_keeps_full_rate_raw_notes_and_delay(self):
        audio = sine(440) + sine(523.25)  # ambiguous for visuals, still recorded
        a = Analyzer(SR)
        a.tone_on = True
        a.feed(audio)
        self.assertEqual(len(a.tone_log), 30)
        self.assertEqual(a.snapshot().lead_note, 0.)
        rec = analyze(audio)
        for hop, note, clarity in a.tone_log:
            if hop > TONE_DELAY:
                i = hop - 1 - TONE_DELAY
                self.assertEqual((rec.tone[i], rec.tclr[i]), (note, clarity))


class MappedLeadTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = song_data(analyze(sine(440, 4.)))

    def setUp(self):
        self.song = PreviewSong(self.data, {})
        self.song.set_pos0(10.)
        self.sync = SongSync(self.song)
        self.sync.set_media(0., 10., True)
        self.song.tone = np.full(self.song.n, 69, np.uint8)
        self.song.tclr = np.full(self.song.n, 150, np.uint8)

    def frame(self, t=1., *, verified=True, lead=0., silent=False, offline=False, **kw):
        if verified:
            self.sync.confirmed_at = t
        idx = (slice(5), slice(5, 16), slice(16, None)) if offline else None
        f = Features(silent=silent, **kw)
        return self.sync.cues.follow(f, t, .01, lead, self.sync, idx)

    def test_only_verified_audio_or_explicit_offline_sampler_can_use_a_map(self):
        self.assertEqual(self.frame(verified=False).lead_note, 0.)
        self.assertEqual(self.frame(silent=True).lead_note, 0.)
        self.song.tone[108:115] = 72
        self.assertEqual(self.frame(lead=.10).lead_note, 72)
        self.assertEqual(self.frame(2., silent=True, offline=True, verified=False).lead_note, 69)
        live = self.frame(2.1, lead_note=62., lead_conf=.7)
        self.assertEqual((live.lead_note, live.lead_conf), (62., .7))

    def test_missing_weak_or_unstable_map_keeps_the_live_frame(self):
        self.song.tone[98:103:2] = 81
        self.assertEqual(self.frame().lead_note, 0.)
        self.song.tclr[:] = 55
        self.assertEqual(self.frame(2.).lead_note, 0.)
        self.song.tclr = None
        self.assertEqual(self.frame(2.).lead_note, 0.)
        del self.song.tone, self.song.tclr
        self.assertEqual(self.frame(3., lead_note=62., lead_conf=.2).lead_note, 62.)

    def test_map_suppresses_brief_octave_flips_but_honours_a_held_octave(self):
        self.song.tone[98:104] = 81
        self.assertEqual(self.frame(1.).lead_note, 69.)
        self.song.tone[96:116] = 81
        self.assertEqual(self.frame(1.).lead_note, 81.)

    def test_movement_visits_follow_song_position_even_after_a_seek(self):
        self.assertEqual(self.frame().movement_visit, 0)
        self.song.movements = [(10., 11., 0, .1), (11., 12., 1, .2), (12., 14., 0, .3)]
        self.assertEqual(self.frame(3.).movement_visit, 2)
        self.assertEqual(self.frame(.5).movement_visit, 1)
        self.assertEqual(self.frame(2.).movement_visit, 2)
