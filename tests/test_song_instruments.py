"""Offline tag, silence, lead and missing-model behavior."""
import json
import unittest
from unittest.mock import patch

import numpy as np

from wled_audio import song_instruments as si

YAMNET_PRESENT = all((si._YAMNET / name).is_file() for name in ("yamnet.onnx", "yamnet_class_map.csv"))


def melody(seconds):
    t = np.arange(seconds * 16000) / 16000
    phase = t * 2 * np.pi * 220 * 2 ** (np.floor(t * 2) % 12 / 12)
    signal = sum(np.sin(phase * k) / k ** 1.5 for k in range(1, 8))
    return np.float32(.2 * signal * np.exp(-5 * (t % .5)))


class InstrumentTests(unittest.TestCase):
    @patch.object(si, "_yamnet")
    def test_backing_fills_only_missing_tags(self, model):
        tags = ("Guitar", .48, {"Guitar": .48}, .01, .9)
        model.return_value = [(i, i+1, "Guitar", tags, []) for i in range(2)]
        mix = [dict(label="Piano"), dict(label="Unknown", vocal_score=.88)]
        result = si.accompaniment(mix, np.zeros(32000), 16000)
        self.assertEqual([row["label"] for row in result], ["Piano", "Guitar"])
        self.assertEqual(result[1]["vocal_score"], .88)
        self.assertEqual(mix[1]["label"], "Unknown")

    def setUp(self):
        self.enterContext(patch.object(si, "_YAMNET", si._YAMNET / "missing"))

    def test_silence_and_short_audio(self):
        with patch.object(si, "ASTModel") as model:
            for n in (0, 1, 200000):
                result = si.analyze(np.zeros(n, np.float32), 16000, {}, {})
                self.assertEqual(result["solos"], [])
                if n:
                    self.assertEqual(result["voices"], [
                        dict(start=0., end=n / 16000, label="Silence", confidence=1.)])
            model.assert_not_called()

    def test_missing_model_spectral_activity_and_gap(self):
        with patch.object(si.ASTModel, "load", return_value=False):
            bass = np.sin(np.arange(44100) * (2 * np.pi * 80 / 44100))
            samples = np.float32(np.r_[bass, bass * .1, bass * 0, bass])
            data = si.analyze(samples, 44100, {"pos0": 300}, {})
        self.assertEqual([r["label"] for r in data["instruments"]], ["Bass", "Silence", "Bass"])
        self.assertEqual([r["label"] for r in data["voices"]], ["Unknown", "Silence", "Unknown"])
        a, b = data["instruments"][0]["activity"]
        self.assertAlmostEqual(a["dbfs"] - b["dbfs"], 20.)
        self.assertEqual(data["solos"], [])
        json.dumps(data, allow_nan=False)

    def test_tag_changes_and_ambiguous_lead(self):
        with patch.object(si, "ASTModel") as factory:
            model = factory.return_value
            model.labels = ["Music", "Singing", "Plucked string instrument", "Guitar", "Piano", "Singing bowl"]
            model.predict.side_effect = [[.9, v, .01, g, p, .01] for v, g, p in
                                         [(.01, .8, .03), (.6, .9, .02), (.01, .04, .8), (.01, .7, .6)]]
            audio = melody(32)
            arrays = dict(tone=np.repeat(np.arange(64) % 12 + 60, 50), tclr=np.full(3200, 190))
            data = si.analyze(audio, 16000, {"pos0": 123}, arrays)
        self.assertEqual([e["label"] for e in data["voices"]], ["Instrumental", "Vocal", "Instrumental"])
        self.assertEqual([(e["label"], e["start"], e["end"]) for e in data["solos"]],
                         [("Guitar solo", 0., 8.), ("Piano solo", 16., 24.)])
        self.assertEqual(data["instruments"][0]["scores"]["Piano"], .03)
        json.dumps(data, allow_nan=False)

    def test_runtime_failure_recomputes_all_scores(self):
        with patch.object(si, "ASTModel") as factory:
            model = factory.return_value
            model.labels = ["Plucked string instrument", "Piano", "Singing bowl"]
            model.predict.side_effect = [[0., .9, 0.], RuntimeError("model stopped")]
            data = si.analyze(melody(10), 16000, {}, {})
        self.assertEqual(data["instrument_method"], "Spectral estimates")
        for event in data["instruments"]:
            self.assertNotIn("Piano", event["scores"])

    @unittest.skipUnless(si.ASTModel().model_present(), "optional local AudioSet weights unavailable")
    def test_local_model_on_synthetic_notes(self):
        data = si.analyze(melody(8), 16000, {}, {})
        self.assertEqual(data["instrument_method"], "AudioSet AST")
        row = data["instruments"][0]
        self.assertGreater(row["scores"]["Piano"], .05)
        self.assertEqual(data["solos"], [])  # no independent lead notes
        json.dumps(data, allow_nan=False)


class YAMNetTests(unittest.TestCase):
    def test_phrase_spans_multiple_predictions(self):
        def intervals():
            for i in range(12):
                name = "Piano" if i < 6 else "Guitar"
                tags = name, .65, {name: .65}, .02, .94
                yield i * .48, (i + 1) * .48, name, tags, []

        arrays = dict(tone=np.repeat(np.arange(12) + 60, 48), tclr=np.full(576, 140))
        data = si._analyze(intervals(), arrays, "YAMNet")
        self.assertEqual([row["label"] for row in data["solos"]], ["Piano solo", "Guitar solo"])
        self.assertEqual([row["lead_pitches"] for row in data["solos"]], [6, 6])
        self.assertEqual(len(data["voices"]), 1)
        arrays["tone"][:] = 65
        self.assertEqual(si._analyze(intervals(), arrays, "YAMNet")["solos"], [])

    @unittest.skipUnless(YAMNET_PRESENT, "optional local YAMNet weights unavailable")
    def test_local_yamnet_boundaries_and_tail(self):
        # Exercise the resampler, partial ending and padding at batch boundaries.
        audio = si.resample_poly(melody(18), 441, 160)
        with patch.object(si, "ASTModel") as fallback:
            data = si.analyze(audio, 44100, {"pos0": 42.}, {})
            fallback.assert_not_called()
        self.assertEqual(data["instrument_method"], "YAMNet")
        rows = data["instruments"]
        self.assertEqual(len(rows), 38)
        for i, row in enumerate(rows):
            self.assertAlmostEqual(row["start"], i * .48)
            self.assertAlmostEqual(row["end"], min((i + 1) * .48, 18))
            self.assertIn("Piano", row["scores"])
            self.assertIn("Guitar", row["scores"])
        self.assertGreater(max(row["scores"]["Electric piano"] for row in rows), .05)
        with patch.object(si, "_BATCH", 5):
            other = list(si._yamnet(audio, 44100))
        np.testing.assert_allclose([r["scores"]["Piano"] for r in rows],
                                   [tags[2]["Piano"] for _, _, _, tags, _ in other], atol=2e-5)
        json.dumps(data, allow_nan=False)

    @unittest.skipUnless(YAMNET_PRESENT, "optional local YAMNet weights unavailable")
    def test_yamnet_failure_restarts_with_ast(self):
        with patch.object(si, "_yamnet", side_effect=RuntimeError("bad weights")), \
                patch.object(si, "ASTModel") as factory:
            model = factory.return_value
            model.labels = ["Plucked string instrument", "Piano", "Singing bowl"]
            model.predict.return_value = [.01, .85, .01]
            data = si.analyze(melody(2), 16000, {}, {})
        self.assertEqual(data["instrument_method"], "AudioSet AST")
        self.assertEqual(data["instruments"][0]["label"], "Piano")
