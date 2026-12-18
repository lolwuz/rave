"""Audio for a new hook estimate must belong to the existing song clock."""
from types import SimpleNamespace
import unittest

import numpy as np

from tests.test_recognition import SR, analyze, song_data, track
from wled_audio.hook_audio import _fingerprint, aligned_audio


class HookAudioTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.wave = track(1)
        cls.other = track(2)  # same tempo, same kick pattern, different notes
        cls.song = SimpleNamespace(pos0=0., **song_data(analyze(cls.wave))["arrays"])

    def test_batch_fingerprint_matches_saved_onsets_across_fft_batches(self):
        env, _ = _fingerprint(np.r_[self.wave, self.wave[:71]])
        self.assertEqual(len(env), len(self.song.env))
        np.testing.assert_allclose(env, self.song.env, rtol=.002, atol=.002)

    def test_correct_capture_after_seek_and_encoder_delay(self):
        # The map only learned seconds 3-14. The other recording has
        # 370 ms of extra intro and a different gain.
        song = SimpleNamespace(pos0=3., env=self.song.env[300:1400],
                               bands=self.song.bands[300:1400], vol=self.song.vol[300:1400])
        wave = np.pad(self.wave * .35, (round(.37 * SR), 0))
        wave.setflags(write=False)
        result = aligned_audio(song, wave)
        np.testing.assert_array_equal(result, self.wave[3*SR:14*SR] * .35)

    def test_song_position_disambiguates_identical_passages(self):
        # Flipping polarity gives the same fingerprint.
        song = SimpleNamespace(pos0=16., env=self.song.env, bands=self.song.bands)
        result = aligned_audio(song, np.r_[self.wave, -self.wave])
        np.testing.assert_array_equal(result, -self.wave)

    def test_same_kick_cannot_confirm_a_different_melody_or_edited_outro(self):
        self.assertIsNone(aligned_audio(self.song, self.other))
        self.assertIsNone(aligned_audio(self.song, np.r_[self.wave[:10*SR], self.other[10*SR:]]))

    def test_reject_a_time_jump_even_with_matching_opening_and_ending(self):
        wave = self.wave.copy()
        wave[6*SR:10*SR] = self.wave[6*SR-2400:10*SR-2400]
        self.assertIsNone(aligned_audio(self.song, wave))

    def test_short_or_missing_audio_must_not_be_invented(self):
        self.assertIsNone(aligned_audio(self.song, self.wave[:-SR]))
        self.assertIsNone(aligned_audio(self.song, self.wave[SR//10:]))
        self.assertIsNone(aligned_audio(self.song, self.wave[:-SR//10]))
        self.assertIsNone(aligned_audio(self.song, np.zeros_like(self.wave)))
        self.assertIsNone(aligned_audio(self.song, np.full_like(self.wave, np.nan)))
        self.assertIsNone(aligned_audio(self.song, self.wave[:, None]))

    def test_allow_confirmed_boundary_silence_only(self):
        song = SimpleNamespace(pos0=0., env=np.pad(self.song.env, 10),
                               bands=np.pad(self.song.bands, ((10, 10), (0, 0))),
                               vol=np.pad(self.song.vol, 10))
        result = aligned_audio(song, self.wave)
        np.testing.assert_array_equal(result, np.pad(self.wave, SR//10))
