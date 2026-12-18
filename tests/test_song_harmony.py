"""Synthetic mixtures with known pitches, bass and changes of key."""
import json
import unittest

import numpy as np

from wled_audio.song_harmony import _keys, analyze


def synth(notes, sr=16000, seconds=1):
    t = np.arange(round(sr * seconds)) / sr
    return np.float32(sum(.1 * np.sin(2 * np.pi * 440 * 2 ** ((m - 69) / 12) * t) for m in notes))


PROGRESSION = [(40, 60, 64, 67), (41, 60, 65, 69), (43, 59, 62, 65), (36, 60, 64, 67)]


class HarmonyTests(unittest.TestCase):
    def test_sparse_keys_keep_profile_fit_without_extra_mode_weight(self):
        chroma = np.zeros((100, 12), dtype=np.float32)
        chroma[:, [9, 0, 1, 4, 7, 11]] = [1., .2, .3, .8, .35, .25]
        sparse = _keys(chroma, 20, 120, [dict(start=0., end=.4)])
        sustained = _keys(chroma, 20, 120, [dict(start=0., end=18.)])
        self.assertEqual(sparse[0]["label"], "A major")
        self.assertEqual(sustained[0]["label"], "A minor")

    def test_passing_bass_does_not_break_a_chord_but_inversion_does(self):
        audio = np.concatenate([synth([bass, 60, 64, 67], seconds=seconds)
                                for bass, seconds in [(36, 1), (38, .2), (36, 1), (40, 1)]])
        chords = analyze(audio, 16000, {}, {})["chords"]
        self.assertEqual([e["label"] for e in chords], ["C", "C/E"])
        self.assertEqual(chords[0]["end"], chords[1]["start"])
        self.assertAlmostEqual(chords[1]["start"], 2.2, delta=.2)

    def test_inversions_polyphony_and_bass(self):
        for sr in (44100, 48000):
            with self.subTest(sr=sr):
                audio = np.concatenate([synth(notes, sr) for notes in PROGRESSION])
                data = analyze(audio, sr, {"pos0": 123, "bpm": 120}, {})
                self.assertEqual([e["label"] for e in data["chords"]], ["C/E", "F", "G7", "C"])
                self.assertEqual(data["chords"][0]["inversion"], 1)
                self.assertEqual(data["chords"][0]["tones"], ["C", "E", "G"])
                self.assertEqual([e["midi"] for e in data["bassline"]], [40, 41, 43, 36])
                for i, notes in enumerate(PROGRESSION):
                    heard = [e["midi"] for e in data["notes"] if e["start"] <= i + .5 < e["end"]]
                    self.assertCountEqual(heard, notes)
                json.dumps(data, allow_nan=False)
                for track in data.values():
                    self.assertEqual(track, sorted(track, key=lambda e: e["start"]))
                    for event in track:
                        self.assertTrue(0 <= event["start"] < event["end"] <= 4)
                        self.assertTrue(0 <= event["confidence"] <= 1)

    def test_modulation_across_fft_batches(self):
        audio = np.concatenate([synth([m + shift for m in notes])
                                for shift in (0, 2) for notes in PROGRESSION * 4])
        keys = analyze(audio, 16000, {"bpm": 120}, {})["keys"]
        self.assertEqual([e["label"] for e in keys], ["C major", "D major"])
        self.assertAlmostEqual(keys[1]["start"], 16, delta=2)
        self.assertEqual(keys[0]["end"], keys[1]["start"])

    def test_minor_and_second_inversion(self):
        audio = np.concatenate([synth([45, 60, 64, 69], seconds=4), synth([43, 60, 64, 67])])
        data = analyze(audio, 16000, {}, {})
        self.assertEqual([e["label"] for e in data["chords"]], ["Am", "C/G"])
        self.assertEqual(data["chords"][1]["inversion"], 2)
        self.assertEqual(data["keys"][0]["label"], "A minor")

    def test_harmonics_do_not_make_a_chord_and_silence_stays_empty(self):
        rest = np.zeros(16000, np.float32)
        bass = synth([45]) + .45 * synth([57]) + .28 * synth([64])
        result = analyze(np.concatenate((rest, bass, rest)), 16000, {}, {})
        self.assertEqual([e["label"] for e in result["notes"]], ["A2"])
        self.assertEqual(result["bassline"], result["notes"])
        self.assertEqual(result["notes"][0]["start"], 1)
        self.assertEqual(result["notes"][0]["end"], 2)
        self.assertFalse(result["chords"] or result["keys"])
        noise = np.random.default_rng(42).normal(0, .1, 16000).astype(np.float32)
        for audio in (rest[:0], rest, noise):
            self.assertEqual(analyze(audio, 16000, {}, {}), dict(chords=[], keys=[], notes=[], bassline=[]))
