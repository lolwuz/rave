"""Synthetic percussion, section cues and offline mood windows."""
import json
import unittest
from unittest.mock import patch

import numpy as np

from wled_audio import song_rhythm as rhythm


class RhythmTests(unittest.TestCase):
    def test_repeated_short_cymbals_do_not_form_a_crash(self):
        levels = np.zeros((300, 5))
        levels[:, 4] = np.tile([1., .9, .8, .7, .6, .5, .4, .3, .05, 0.], 30)
        hits = rhythm._drums(levels, 3.)
        self.assertGreater(len(hits), 20)
        self.assertEqual(set(h["label"] for h in hits), {"hi-hat"})

    @patch.object(rhythm.DiscogsModel, "present", return_value=False)
    def test_decays_and_simultaneous_crash(self, _):
        sr = 48000
        t = np.arange(sr) / sr
        noise = np.random.default_rng(42).normal(size=sr)
        high = np.diff(noise, prepend=0)
        kick = np.sin(t * 2 * np.pi * 60) * np.exp(-15 * t)
        audio = np.concatenate([kick, np.sin(t * 2 * np.pi * 180) * np.exp(-13 * t),
                                noise * np.exp(-30 * t), high * np.exp(-70 * t),
                                kick + high * np.exp(-4 * t), np.zeros(sr),
                                .01 * kick]).astype(np.float32) * .1
        data = rhythm.analyze(audio, sr, {"pos0": 17}, {})
        hits = data["drums"]
        for i, label in enumerate(["kick", "tom", "snare", "hi-hat", "crash"]):
            self.assertTrue(any(h["label"] == label and abs(h["start"] - i) < .04 for h in hits), hits)
        self.assertTrue(any(h["label"] == "kick" and abs(h["start"] - 4) < .04 for h in hits))
        json.dumps(data, allow_nan=False)
        for rows in data.values():
            for row in rows:
                self.assertTrue(0 <= row["start"] < row["end"] <= 7)
        first, last = data["emotion"]
        self.assertIn("proxy", first["method"])
        self.assertGreater(first["energy"], last["energy"])
        self.assertGreater(first["valence"], last["valence"])

    def test_swing_over_changing_tempo(self):
        beats = np.cumsum(np.r_[0, np.linspace(.6, .4, 32)])
        hits = []
        for i, (start, end) in enumerate(zip(beats, beats[1:])):
            ratio = .5 if i < 16 else 2/3
            hits.extend(dict(start=t) for t in (start, start + .01, start + (end-start)*ratio))
        first, last = rhythm._groove(hits, beats, 4, beats[-1])
        self.assertEqual([first["label"], last["label"]], ["Straight", "Swing"])
        self.assertAlmostEqual(last["swing_percent"], 66.7, places=1)
        self.assertEqual(last["hits_per_beat"], 2)

    def test_structure_preserves_original_map_and_partial_capture(self):
        sections = [[0, 16, "verse"], [16, 24, "chorus"], [24, 32, "breakdown"],
                    [32, 40, "chorus"], [40, 48, "verse"]]
        meta = dict(bpm=120, sections=sections)
        arrays = dict(inten=np.repeat([10, 90, 200, 30, 200, 10], 800), downbeats=np.arange(0, 48, 2))
        rows = rhythm._structure(meta, arrays, 48)
        self.assertEqual([r["label"] for r in rows],
                         ["verse", "pre-chorus", "chorus", "bridge", "chorus", "outro"])
        self.assertEqual([r["start"] for r in rows], list(range(0, 48, 8)))
        self.assertEqual(sections[0], [0, 16, "verse"])
        meta["duration"] = 100
        self.assertEqual(rhythm._structure(meta, arrays, 48)[-1]["label"], "verse")

    def test_sixteenth_swing_and_triplets(self):
        beats = np.arange(17) * .5
        for pattern, expected in (((0, 1/3, .5, 5/6), "Swing"), ((0, 1/3, 2/3), "Triplets")):
            hits = [dict(start=beat + .5 * frac) for beat in beats[:-1] for frac in pattern]
            row = rhythm._groove(hits, beats, 4, 8)[0]
            self.assertEqual(row["label"], expected)
            if expected == "Swing":
                self.assertEqual(row["subdivision"], "sixteenth")
                self.assertAlmostEqual(row["swing_percent"], 66.7, places=1)

    @patch.object(rhythm.MoodHeads, "present", return_value=True)
    @patch.object(rhythm, "DiscogsModel")
    def test_mood_heads_per_window(self, factory, _):
        model = factory.return_value
        model.labels = ["style"]
        model.predict.side_effect = [np.array([0.] + [float(k == name) for k in rhythm.MOOD_KEYS])
                                     for name in ("happy", "sad")]
        audio = np.ones(12 * 16000, np.float32) * .01
        first, last = rhythm.analyze(audio, 16000, {}, {})["emotion"]
        self.assertGreater(first["valence"], 0)
        self.assertLess(last["valence"], 0)
        self.assertEqual(last["start"], 6)
        model.download.assert_not_called()

    def test_silence(self):
        for length in (0, 100000):
            self.assertFalse(any(rhythm.analyze(np.zeros(length, np.float32), 16000, {}, {}).values()))
