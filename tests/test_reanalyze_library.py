"""Exercise batch song matching and persistence without touching the actual library."""
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from tools import reanalyze_library as batch
from wled_audio import learn, song_data


class BatchTests(unittest.TestCase):
    def test_only_shorten_frozen_overruns_with_confirmed_duration(self):
        import zlib
        from wled_audio import preview
        with tempfile.TemporaryDirectory() as folder, patch.object(preview, "CACHE", folder), \
                patch.object(learn, "SONG_DIR", folder):
            name = Path(folder, f"{zlib.crc32(b'artist|song - edit'):08x}.npy")
            np.save(name, np.ones(50))
            cache = name.with_suffix(".json")
            info = dict(ok=True, artist="Artist", title="Song (Edit)", duration=120)
            cache.write_text(json.dumps(info))
            meta = dict(key="sample", title="Artist – Song - Edit", duration=121., seconds=300.)
            np.savez(learn.song_file("sample"), env=np.arange(30000))
            self.assertIsNone(batch.repair_source(meta))
            np.savez(learn.song_file("sample"), env=np.zeros(30000))
            self.assertEqual(batch.repair_source(meta), ("Artist", "Song - Edit", name))
            cache.write_text(json.dumps(dict(info, duration=140)))
            self.assertIsNone(batch.repair_source(meta))

    def test_preview_identity_and_partial_duration(self):
        import zlib
        from wled_audio import preview
        with tempfile.TemporaryDirectory() as folder, patch.object(preview, "CACHE", folder):
            name = Path(folder, f"{zlib.crc32(b'artist|song'):08x}.npy")
            np.save(name, np.ones(50))
            cache = name.with_suffix(".json")
            meta = dict(title="Artist – Song", duration=320., seconds=50.)
            cache.write_text(json.dumps(dict(ok=True, artist="Unrelated", title="Song")))
            self.assertIsNone(batch.repair_source(meta))
            cache.write_text(json.dumps(dict(ok=True, artist="Artist", title="Song")))
            self.assertEqual(batch.repair_source(meta), ("Artist", "Song", name))
            self.assertIsNone(batch.repair_source(dict(meta, seconds=319.)))
            self.assertIsNone(batch.repair_source(dict(meta, source="file")))

    def test_backup_replacement_and_rollback(self):
        with tempfile.TemporaryDirectory() as folder, \
                patch.object(learn, "SONG_DIR", folder), patch.object(batch, "REPORT", Path(folder)):
            meta = dict(key="sample", learned_at=42., seconds=42.)
            path = Path(learn.song_file("sample"))
            np.savez(path, meta=json.dumps(meta))
            original = path.read_bytes()
            lyrics = path.with_suffix(".lyrics.json")
            lyrics.write_text('{"keep":true}')
            staged = Path(folder) / "stage"
            staged.mkdir()
            updated = dict(meta, learned_at=55., seconds=240.)
            np.savez(staged / path.name, meta=json.dumps(updated))
            match = dict(video="recording")
            (staged / path.name).with_suffix(".analysis.json").write_text(json.dumps(
                dict(learned_at=55., key=meta["key"], complete=True, youtube_backfill=match)))
            (staged / path.name).with_suffix(".ready.json").write_text(json.dumps(
                dict(version=song_data.VERSION, learned_at=55., models=batch.song_models.available())))
            with self.assertRaises(RuntimeError):
                batch.install_replacement(meta, staged, [batch.signature(path), None, None], {})
            self.assertEqual(path.read_bytes(), original)
            self.assertFalse(path.with_suffix(".analysis.json").exists())
            # The failed read-back moved the replacement sidecars back to staging.
            np.savez(staged / path.name, meta=json.dumps(updated))
            batch.install_replacement(meta, staged, [batch.signature(path), None, None], match)
            self.assertEqual(song_data.read_map("sample")["meta"], updated)
            self.assertEqual(next((Path(folder) / "maps").glob("*/*.npz")).read_bytes(), original)
            self.assertEqual(lyrics.read_text(), '{"keep":true}')

    def test_long_upload_for_a_short_capture(self):
        examples = [dict(title="Song", channel=channel, id=vid, duration=duration)
                    for vid, channel, duration in (("0123456789a", "Artist", 960),
                                                   ("0123456789b", "Unrelated", 960),
                                                   ("0123456789c", "Artist", 12))]
        with patch.object(batch.fullsong, "_search", return_value=examples):
            self.assertEqual(batch.recovery_candidates("Artist - Topic", "Song", 116), ["0123456789a"])

    def test_prefix_does_not_change_import_duration_guard(self):
        import soundfile as sf
        with tempfile.TemporaryDirectory() as folder:
            path = str(Path(folder) / "short.wav")
            sf.write(path, np.zeros(48000), 16000)
            self.assertEqual(len(batch.fullsong._decode(path, prefix_seconds=1.5)), 72000)
            with self.assertRaises(ValueError):
                batch.fullsong._decode(path, max_seconds=2)

    def test_partial_capture_alignment_and_mismatch(self):
        full = np.random.default_rng(42).exponential(1., 30000)
        capture = full[521:5221]
        match = batch.alignment(capture, full)
        self.assertAlmostEqual(match["offset"], 5.21)
        self.assertEqual(match["matches"], 5)
        self.assertIsNone(batch.alignment(capture, full[10000:]))
        self.assertIsNone(batch.alignment(capture, full[:3200]))
        self.assertIsNone(batch.alignment(capture, np.zeros_like(full)))

    def test_trim_and_pad_are_relative_to_map(self):
        audio = np.arange(90, dtype=np.float32)
        with patch.object(batch, "SR", 10):
            np.testing.assert_array_equal(batch.fit_audio(audio, .3, 5.), audio[3:53])
            np.testing.assert_array_equal(batch.fit_audio(audio, -.2, 5.), np.r_[0, 0, audio[:48]])
            np.testing.assert_array_equal(batch.fit_audio(audio, 5., 5.), np.r_[audio[50:], np.zeros(10)])

    def test_staged_analysis_and_concurrent_edit(self):
        with tempfile.TemporaryDirectory() as folder, \
                patch.object(learn, "SONG_DIR", folder), patch.object(batch, "REPORT", Path(folder)), \
                patch("wled_audio.song_stems._weights", return_value=None), \
                patch("wled_audio.song_models.available", return_value={"crema": False, "jamendo": False}):
            meta = dict(key="sample", learned_at=42, seconds=4., title="Artist – Song")
            path = Path(learn.song_file("sample"))
            np.savez(path, meta=json.dumps(meta))
            original = path.read_bytes()
            info = path.with_suffix(".analysis.json")
            info.write_text('{"existing":true}')
            old = [batch.signature(info), None]
            lyrics = path.with_suffix(".lyrics.json")
            lyrics.write_text('{"example":true}')
            data = song_data.study(np.zeros(4 * 16000, np.float32), 16000,
                                   dict(meta=meta, arrays={}), persist=False)
            self.assertTrue(data["complete"])
            self.assertEqual(info.read_text(), '{"existing":true}')
            self.assertFalse(path.with_suffix(".ready.json").exists())
            batch.publish(meta, data, {"offset": 0.}, old)
            self.assertEqual(path.read_bytes(), original)
            self.assertEqual(lyrics.read_text(), '{"example":true}')
            self.assertEqual((Path(folder) / "previous" / info.name).read_text(), '{"existing":true}')
            self.assertFalse(song_data.needs_study(meta, False))
            with self.assertRaises(RuntimeError):
                batch.publish(meta, data, {"offset": 0.}, old)
