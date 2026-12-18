"""Verify a live Play Along replay without touching the song library or a model."""
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np

from wled_audio import song_data
from wled_audio.analysis import HOP_RATE, NB


class ReplayMelodyTests(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(42)
        n = 64 * HOP_RATE
        self.song = SimpleNamespace(
            pos0=0., meta=dict(seconds=64),
            env=rng.random(n, dtype=np.float32),
            bands=rng.integers(0, 256, (n, NB), dtype=np.uint8),
        )
        self.hops = np.arange(n)
        self.enterContext(patch.object(song_data, "needs_melody", return_value=True))
        self.add = self.enterContext(patch.object(song_data, "add_melody"))

    def replay(self, hops, pos0=0.):
        sr = 16000
        audio = np.linspace(-1., 1., len(hops) * (sr // HOP_RATE), dtype=np.float32)
        return SimpleNamespace(
            pos0=pos0, sr=sr, n=len(hops), _audio_n=len(audio), audio=Mock(return_value=audio),
            flux=self.song.env[hops], fkick=self.song.env[hops], bands=self.song.bands[hops],
        )

    def test_missing_opening_or_ending_cannot_be_filled_in(self):
        for missing in (10, 190):
            for rec in (self.replay(self.hops[missing:], missing / HOP_RATE),
                        self.replay(self.hops[:-missing])):
                with self.subTest(missing=missing, pos0=rec.pos0):
                    song_data.add_replay_melody(self.song, rec)
                    rec.audio.assert_not_called()
                    self.add.assert_not_called()

    def test_ten_second_edit_between_matching_passages(self):
        # A replacement that also preserves the rhythm must fail the band check.
        for same_rhythm in (False, True):
            with self.subTest(same_rhythm=same_rhythm):
                rec = self.replay(self.hops)
                section = slice(2700, 3700)
                rec.bands[section] = rec.bands[:1000]
                if not same_rhythm:
                    rec.flux[section] = rec.flux[:1000]
                    rec.fkick[section] = rec.fkick[:1000]
                song_data.add_replay_melody(self.song, rec)
                rec.audio.assert_not_called()
                self.add.assert_not_called()

    def test_complete_replay_trims_to_map_at_the_correct_player_position(self):
        # The same passage appears twice. The replay starts 3 seconds before the map.
        self.song.pos0 = 4.5
        rec = self.replay(np.r_[self.hops[-300:], self.hops, self.hops], pos0=1.5)
        song_data.add_replay_melody(self.song, rec)
        self.add.assert_called_once()
        song, audio, sr = self.add.call_args.args
        self.assertIs(song, self.song)
        self.assertEqual(sr, rec.sr)
        np.testing.assert_array_equal(audio, rec.audio.return_value[3*sr:67*sr])

    def test_missing_samples_despite_matching_features(self):
        rec = self.replay(self.hops)
        rec.audio.return_value = rec.audio.return_value[:-rec.sr]
        song_data.add_replay_melody(self.song, rec)
        self.add.assert_not_called()
