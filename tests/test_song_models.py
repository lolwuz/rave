"""Offline model contracts, decoder behaviour and optional real ONNX smoke tests."""
import json
import unittest
from unittest.mock import patch

import numpy as np

from wled_audio import song_harmony as harmony, song_models as models
from tests.test_song_harmony import synth


class ChordDecoderTests(unittest.TestCase):
    def test_vocabulary_and_no_chord(self):
        names = [name for name, _, _ in models._TAGS]
        self.assertEqual(len(set(names)), 168)
        self.assertEqual(names[0], "A#:7")
        self.assertEqual(names[-1], "G:sus4")
        tags = np.zeros((50, 170), np.float32)
        tags[:10, names.index("C:maj")] = 1
        tags[10:20, -2] = 1
        tags[20:30, names.index("F#:min7")] = 1
        tags[30:40, -1] = 1
        tags[40:, names.index("G:7")] = 1
        bass = np.zeros((50, 13), np.float32)
        bass[:, 12] = 1
        rows = models._decode(tags, bass, np.ones(50, bool), 4.7)
        self.assertEqual([r["label"] for r in rows], ["C", "F#m7", "G7"])
        self.assertEqual(rows[-1]["end"], 4.7)
        self.assertTrue(all(a["end"] < b["start"] for a, b in zip(rows, rows[1:])))
        self.assertEqual(rows[1]["tones"], ["F#", "A", "C#", "E"])
        json.dumps(rows, allow_nan=False)

    def test_silence_and_inversions(self):
        tags = np.zeros((42, 170), np.float32)
        tags[:, [x[0] for x in models._TAGS].index("C:maj")] = 1
        lows = np.zeros((42, 13), np.float32)
        lows[:16, 0] = 1
        lows[16:, 4] = 1
        active = np.ones(42, bool)
        active[28:34] = False
        events = models._decode(tags, lows, active, 4)
        self.assertEqual([e["label"] for e in events], ["C", "C/E", "C/E"])
        self.assertEqual(events[0]["end"], events[1]["start"])
        self.assertLess(events[1]["end"], events[2]["start"])
        self.assertEqual(events[1]["inversion"], 1)
        self.assertFalse(models._decode(tags, lows, ~np.ones(42, bool), 4))

    def test_batch_alignment_and_tail(self):
        class Fake:
            def run(self, names, inputs):
                wave = inputs["audio"][0]
                first = wave[::models._HOP]
                return [np.tile(first[:, None], (1, width)) for width in (170, 13)]
        with patch.object(models, "_session", return_value=Fake()):
            audio = np.linspace(0, .9, 976 * 4096 + 23, dtype=np.float32)
            scores, bass, active = models._crema_frames(audio, 44100)
            self.assertEqual(len(active), 976)
            np.testing.assert_array_equal(scores[:, 0], audio[::4096][:976])
            np.testing.assert_array_equal(bass[:, 0], scores[:, 0])

    def test_clean_chord_and_noise_guards(self):
        audio = synth([40, 60, 64, 67])
        source = harmony.analyze(audio, 16000, {}, {})
        with patch.object(models, "_session", side_effect=AssertionError):
            chords = models.chords(audio, 16000, source["chords"], source["notes"])
        self.assertEqual(chords[0]["label"], "C/E")
        notes = [dict(start=0., end=1., midi=n) for n in (48, 60)]
        self.assertFalse(models._tonal_frames(notes, 10).any())
        self.assertTrue(models._tonal_frames(notes + [dict(start=0., end=1., midi=64)], 10).all())

    def test_sustained_voicings_across_all_roots(self):
        for intervals, suffix in [((0, 4, 7), ""), ((0, 3, 7), "m"), ((0, 4, 7, 10), "7"),
                                  ((0, 3, 7, 10), "m7"), ((4, 7, 12), "/")]:
            with self.subTest(intervals=intervals):
                audio = np.concatenate([synth([m + n for n in intervals], seconds=2)
                                        for m in range(48, 60)])
                data = harmony.analyze(audio, 16000, {}, {})
                with patch.object(models, "_session", side_effect=AssertionError):
                    rows = models.chords(audio, 16000, data["chords"], data["notes"])
                for i, root in enumerate(harmony._PC):
                    expected = root + suffix
                    if suffix == "/":
                        expected += harmony._PC[(i + 4) % 12]
                    self.assertEqual([r["label"] for r in rows if r["start"] <= 2*i+1 < r["end"]],
                                     [expected])

    @unittest.skipUnless(models.available()["crema"], "optional CREMA weights absent")
    def test_real_model_silence_noise_and_batched_audio(self):
        audio = np.random.default_rng(42).normal(0, .1, 160000).astype(np.float32)
        self.assertEqual(models.chords(audio, 16000, [], []), [])
        self.assertEqual(models.chords(audio * 0, 16000, [], None), [])
        audio = np.concatenate([synth(notes, seconds=2) for notes in
                                [(36, 60, 64, 67), (41, 60, 65, 69), (43, 59, 62, 67)]])
        rows = models.chords(audio, 16000, [], None)
        self.assertTrue(rows)
        self.assertTrue(all(0 <= e["start"] < e["end"] <= 6 for e in rows))


class InstrumentModelTests(unittest.TestCase):
    def test_layers_and_suppressed_stems(self):
        scores = dict(piano=.78, electricguitar=.68, drums=.8, bass=.41)
        levels = dict(vocals=-21., drums=-70., bass=-19., other=-20.)
        found = models._families(scores, levels)
        self.assertEqual(set(found), {"Piano", "Electric guitar", "Bass"})
        self.assertIn("Drums", models._families(scores, None))
        self.assertFalse(models._families({"violin": .24}, None))

    def test_silence_and_isolated_prediction_do_not_invent_tags(self):
        frames = np.ones((5, 1), np.float32)
        audio = np.ones(2400, np.float32)
        audio[960:] = np.sin(np.arange(1440)) + .3 * np.sin(.33 * np.arange(1440))
        events = models._tag_events(audio, 1000, ["piano"], frames, None)
        self.assertEqual([e["label"] for e in events], ["Silence"] * 2 + ["Piano"] * 3)
        frames[[0, 1, 3, 4]] = 0
        events = models._tag_events(audio, 1000, ["piano"], frames, None)
        self.assertEqual(events[2]["label"], "Unknown")

    def test_white_noise_and_bare_sinusoid_are_not_instruments(self):
        rng = np.random.default_rng(42)
        self.assertFalse(models._has_timbre(rng.normal(0, .1, 23040), 48000))
        self.assertFalse(models._has_timbre(synth([69]), 16000))
        self.assertTrue(models._has_timbre(synth([48, 52, 55]), 16000))

    def test_one_missing_model_keeps_the_other_and_originals(self):
        data = dict(chords=[dict(label="old")], instruments=[dict(label="prior")])
        with patch.object(models, "available", return_value=dict(crema=True, jamendo=True)), \
                patch.object(models, "chords", side_effect=ValueError("broken")), \
                patch.object(models, "instruments", return_value=[dict(label="new")]), \
                self.assertLogs(level="WARNING"):
            models.refine(data, np.ones(16000), 16000)
        self.assertEqual(data["model_warnings"], {"crema": "broken"})
        self.assertEqual(data["chords"][0]["label"], "old")
        self.assertEqual(data["previous_instruments"][0]["label"], "prior")
        self.assertEqual(data["instruments"][0]["label"], "new")

    @unittest.skipUnless(models.available()["jamendo"], "optional instrument models absent")
    def test_local_instrument_frames_cross_batch(self):
        audio = synth([48, 52, 55], seconds=24.01)
        rows = models.instruments(audio, 16000, None)
        self.assertEqual(len(rows), 51)
        self.assertEqual(len(rows[0]["scores"]), 40)
        self.assertEqual(rows[-1]["end"], 24.01)
        self.assertTrue(all(a["end"] == b["start"] for a, b in zip(rows, rows[1:])))
        json.dumps(rows, allow_nan=False)
