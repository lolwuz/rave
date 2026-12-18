"""Local lyric import and the interface to optional Whisper inference."""
import json
import unittest
from unittest.mock import patch

import numpy as np

from wled_audio import song_lyrics as lyrics


class ImportTests(unittest.TestCase):
    def test_partial_capture(self):
        data = lyrics.from_text("[00:05]First\n[00:09]Second", 10, pos0=7)
        self.assertEqual([(e["start"], e["end"]) for e in data["lyrics"]], [(0., 2.), (2., 10.)])

    def test_lrc_sort_repeat_blank_line_and_offset(self):
        data = lyrics.from_text("\ufeff[ar:Artist]\n[offset:-250]\n[00:04.25][00:00.1]Hold on\n"
                                "[00:02.500]<00:02.500>Stay\n[00:03]\n[00:20]Late", 6)
        self.assertEqual([(e["start"], e["end"], e["label"]) for e in data["lyrics"]],
                         [(0, 2.25, "Hold on"), (2.25, 2.75, "Stay"), (4, 6, "Hold on")])
        json.dumps(data, allow_nan=False)

    def test_no_fake_lines(self):
        for text in ("", "[ti:Title]\n[ar:Artist]", "[00:15]Outside"):
            result = lyrics.from_text(text, 10)
            self.assertFalse(result["lyrics"])
            self.assertFalse(result["meaning"])

    def test_plain_text_and_progression(self):
        data = lyrics.from_text("[Verse 1]\nAlone and lost\n\nSilver satellites\nHoop en liefde", 15)
        self.assertEqual([e["start"] for e in data["lyrics"]], [0, 5, 10])
        self.assertIn("estimate", data["lyrics_status"])
        opening, middle, closing = data["meaning"]
        self.assertIn("lost", opening["evidence"])
        self.assertEqual(opening["sentiment"], "negative")
        self.assertEqual(middle["themes"], [])
        self.assertIn("satellites", middle["key_terms"])
        self.assertEqual(closing["sentiment"], "positive")
        self.assertEqual(lyrics.from_text("Not happy", 10)["meaning"][0]["sentiment"], "negative")


class TranscriptionTests(unittest.TestCase):
    @patch.object(lyrics, "model_path", return_value="local")
    @patch.object(lyrics, "_transcribe")
    def test_loop_and_instrumental_filter_only_for_machine_transcripts(self, transcribe, path):
        loop = "echo again " * 40
        transcribe.return_value = [(0., 1., "Impossible"), (1., 3., "Again again"), (3., 9., loop)]
        voices = [dict(start=1., end=9., label="Vocal")]
        result = lyrics.analyze(np.ones(900), 100, {}, {}, voices=voices)
        for field in ("lyrics", "vocals_text"):
            self.assertEqual([r["label"] for r in result[field]], ["Again again"])
        self.assertEqual(lyrics.from_text(loop, 9.)["lyrics"][0]["label"], loop.strip())

    @patch.object(lyrics, "model_path", return_value=None)
    def test_unavailable_or_silent(self, path):
        silence = lyrics.analyze(np.zeros(50), 50, {}, {})
        self.assertFalse(silence["lyrics"])
        path.assert_not_called()
        result = lyrics.analyze(np.ones(50), 50, {}, {})
        self.assertIn("Whisper", result["lyrics_status"])
        self.assertEqual(result["vocals_text"], [])

    @patch.object(lyrics, "model_path", return_value="local")
    @patch.object(lyrics, "_transcribe")
    def test_capture_time_and_nonwords(self, transcribe, path):
        transcribe.return_value = [(-.1, 1, "[Music]"), (1., 2.2, "♪ Hope ♪"), (4., 5., "Outside")]
        data = lyrics.analyze(np.ones(100), 50, {"pos0": 123}, {})
        self.assertEqual(len(data["lyrics"]), 1)
        line = data["lyrics"][0]
        self.assertEqual((line["label"], line["start"], line["end"]), ("Hope", 1., 2.))
        self.assertEqual(data["vocals_text"][0]["label"], "♪ Hope ♪")
        json.dumps(data, allow_nan=False)
        transcribe.side_effect = ImportError("torch")
        self.assertIn("torch", lyrics.analyze(np.ones(100), 50, {}, {})["lyrics_status"])
