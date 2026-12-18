"""Offline stem export tests, independent of any installed model."""
import unittest
from unittest.mock import patch

import numpy as np

from wled_audio import song_stems


class StemTests(unittest.TestCase):
    def setUp(self):
        self.weights = self.enterContext(patch.object(song_stems, "_weights", return_value=None))

    def check_mix(self, audio, stems):
        self.assertEqual(tuple(stems), ("vocals", "bass", "drums", "other"))
        for wave in stems.values():
            self.assertEqual(wave.dtype, np.float32)
            self.assertEqual(wave.shape, audio.shape)
            self.assertFalse(np.shares_memory(wave, audio))
        np.testing.assert_allclose(sum(stems.values()), audio, atol=2e-7)

    def test_silence_and_short_clips(self):
        for n in (0, 1, 21, 256, 2001):
            audio = np.zeros(n, np.float32)
            stems, method = song_stems.separate(audio, 48000)
            self.assertEqual(method, "spectral")
            self.check_mix(audio, stems)
            for wave in stems.values():
                self.assertFalse(wave.any())

    def test_spectral_estimates(self):
        sr = 16000
        t = np.arange(2 * sr) / sr
        examples = {"bass": np.sin(2 * np.pi * 60 * t),
                    "drums": (t == 1).astype(float),
                    "vocals": np.sin(2 * np.pi * 660 * t) * (abs(t - 1) < 0.1),
                    "other": np.sin(2 * np.pi * 3500 * t)}
        for target, audio in examples.items():
            with self.subTest(target=target):
                stems, method = song_stems.separate(audio, sr)
                self.check_mix(audio, stems)
                self.assertGreater(np.linalg.norm(stems[target]), 0.7 * np.linalg.norm(audio))

    def test_block_edges_match_single_pass(self):
        audio = np.random.default_rng(42).uniform(-1, 1, 90035).astype(np.float32)
        audio.flags.writeable = False
        reference, _ = song_stems.separate(audio, 44100)
        with patch.object(song_stems, "_BLOCK_FRAMES", 43):
            stems, _ = song_stems.separate(audio, 44100)
        self.check_mix(audio, stems)
        for name, wave in stems.items():
            np.testing.assert_allclose(wave, reference[name], atol=2e-6)

    def test_broken_optional_model_does_not_leave_partial_results(self):
        def fail(audio, sr, weights, stems):
            for wave in stems.values():
                wave.fill(np.nan)
            raise RuntimeError("model failed")

        self.weights.return_value = object()
        audio = np.ones(700, np.float32)
        with patch.object(song_stems, "_demucs", side_effect=fail) as model:
            stems, method = song_stems.separate(audio, 48000)
            model.assert_called_once()
        self.assertEqual(method, "spectral")
        self.check_mix(audio, stems)

    def test_cached_model_uses_original_mix_for_residual(self):
        def predict(audio, sr, weights, stems):
            for i, name in enumerate(song_stems.STEMS):
                stems[name][:] = audio * (0.1 * (i + 1))
            stems["other"][:] = 0  # simulate a model that misses the backing track

        self.weights.return_value = object()
        audio = np.linspace(-1, 1, 1000, dtype=np.float32)
        with patch.object(song_stems, "_demucs", side_effect=predict):
            stems, method = song_stems.separate(audio, 44100)
        self.assertEqual(method, "hdemucs_high")
        self.check_mix(audio, stems)
        np.testing.assert_allclose(stems["other"], 0.4 * audio, atol=1e-7)
