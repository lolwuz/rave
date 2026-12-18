"""Exercise the real block and fade loop without installing a torch model."""
import sys
import unittest
from unittest.mock import MagicMock, Mock, patch

import numpy as np

from wled_audio import song_stems


class EarlyStemsTests(unittest.TestCase):
    sr = 1000

    def setUp(self):
        torch = MagicMock()
        torch.get_num_threads.return_value = 2
        torch.cuda.is_available.return_value = False
        models = Mock()
        self.model = models.hdemucs_high.return_value
        self.model.side_effect = self.predict
        self.enterContext(patch.dict(sys.modules, {"torch": torch, "torchaudio.models": models}))
        self.enterContext(patch.object(song_stems, "_weights", return_value="cached"))
        self.enterContext(patch.object(song_stems.signal, "resample_poly",
                                       lambda samples, *args, **kwargs: samples))
        self.audio = np.tile(np.array([1., -1.], np.float32), 90 * self.sr)
        self.audio.flags.writeable = False

    def predict(self, stereo):
        # A different prediction in every block exposes unfinished crossfades.
        # The model's 'other' is intentionally wrong, as in the export tests.
        values = np.array([.1, .2, 99., .4], np.float32) * self.model.call_count / 100
        block = Mock()
        block.mean.return_value.cpu.return_value.numpy.return_value = values.repeat(6 * self.sr).reshape(4, -1)
        return [block]

    def reference(self):
        stems, method = song_stems.separate(self.audio, self.sr)
        self.assertEqual(method, "hdemucs_high")
        count = self.model.call_count
        self.model.reset_mock()
        return stems, count

    def test_previews_are_cumulative_from_only_committed_samples(self):
        expected, count = self.reference()
        windows, updates = [], []

        def trace(parts, sr):
            windows.append({k: v.copy() for k, v in parts.items()})
            return [dict(start=i + .03, end=i + .35, label="vocal", midi=66, confidence=.9)
                    for i in range(len(parts["vocals"]) // sr)]

        def receive(events):
            updates.append([e["start"] for e in events])
            events[0]["start"] = -1
            events.clear()

        with patch("wled_audio.song_leads.extract", side_effect=trace):
            actual, method = song_stems.separate(self.audio, self.sr, on_leads=receive)
        self.assertEqual(method, "hdemucs_high")
        self.assertEqual(self.model.call_count, count)
        self.assertEqual(updates, [[i + .03 for i in range(n)] for n in (34, 95, 155)])
        self.assertEqual(len(windows), 3)
        for name in expected:
            self.assertEqual(actual[name].tobytes(), expected[name].tobytes())
            for parts, (start, end) in zip(windows, ((0, 38500), (30000, 99000), (91000, 159500))):
                np.testing.assert_array_equal(parts[name], expected[name][start:end])

    def test_preview_errors_do_not_affect_separation(self):
        expected, count = self.reference()
        for fail in ("extraction", "callback"):
            self.model.reset_mock()
            callback = Mock(side_effect=RuntimeError("busy"))
            with self.subTest(fail=fail), patch("wled_audio.song_leads.extract", return_value=[]) as trace:
                if fail == "extraction":
                    trace.side_effect = RuntimeError("no analysis")
                actual, method = song_stems.separate(self.audio, self.sr, on_leads=callback)
                self.assertEqual(method, "hdemucs_high")
                self.assertEqual(self.model.call_count, count)
                self.assertEqual(callback.call_count, int(fail == "callback"))
                for name in expected:
                    self.assertEqual(actual[name].tobytes(), expected[name].tobytes())

    def test_short_tracks_and_near_end_use_only_the_final_analysis(self):
        callback = Mock()
        with patch("wled_audio.song_leads.extract") as trace:
            for seconds in (6, 50):
                _, method = song_stems.separate(self.audio[:seconds * self.sr], self.sr, on_leads=callback)
                self.assertEqual(method, "hdemucs_high")
            trace.assert_not_called()
        callback.assert_not_called()

    def test_no_preview_from_spectral_fallback(self):
        callback = Mock()
        with patch.object(song_stems, "_weights", return_value=None):
            _, method = song_stems.separate(self.audio, self.sr, on_leads=callback)
        self.assertEqual(method, "spectral")
        callback.assert_not_called()
