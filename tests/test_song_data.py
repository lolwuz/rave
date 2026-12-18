"""Use a private library and generated audio. No real playback or downloads."""
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import soundfile as sf

from wled_audio import learn, song_data as data, song_lyrics, song_meaning
from wled_audio.analysis import Analyzer
from wled_audio.bridge_songs import SongLibrary, overview


class SongDataTests(unittest.TestCase):
    def setUp(self):
        root = tempfile.TemporaryDirectory()
        self.addCleanup(root.cleanup)
        self.folder = Path(root.name)
        self.enterContext(patch.object(learn, "SONG_DIR", str(self.folder / "songs")))
        self.enterContext(patch("wled_audio.song_stems._weights", return_value=None))
        self.enterContext(patch("wled_audio.song_lyrics.model_path", return_value=None))
        self.enterContext(patch("wled_audio.song_rhythm.DiscogsModel.present", return_value=False))
        self.enterContext(patch("wled_audio.song_instruments.ASTModel.load", return_value=False))
        self.enterContext(patch("wled_audio.song_instruments._YAMNET", self.folder))
        self.enterContext(patch("wled_audio.learn._model_grid", return_value=None))
        self.song = self.folder / "Test song.wav"
        t = np.arange(4 * 16000) / 16000
        self.audio = np.float32(sum(.1 * np.sin(2 * np.pi * f * t) for f in (130.81, 329.63, 392)))
        sf.write(self.song, self.audio, 16000)

    def test_import_browse_export_forget(self):
        stages = []
        key = data.import_song(self.song, True, stages.append)
        self.assertEqual(stages[-1], "Ready")
        report, events = overview(key)
        self.assertEqual(report["title"], "Test song")
        self.assertEqual(report["seconds"], 4)
        self.assertTrue(report["savedStems"])
        self.assertEqual(events["chords"][0]["label"], "C")
        self.assertEqual(len(events["stem_levels"]), 4)
        self.assertEqual(events["lyrics"], [])
        self.assertIn("Whisper", report["lyricsStatus"])
        result = data.read_map(key)
        self.assertFalse(data.needs_study(result["meta"], True))
        self.assertEqual(len(result["arrays"]["bands"]), 400)
        for name in data.STEMS:
            path = data.stem_path(result["meta"], name)
            self.assertEqual(sf.info(path).frames, 48000 * 4)
        data.attach_lyrics(result["meta"], "[00:01.00]Sunrise\n[00:03.5]Home")
        out = self.folder / "data.json"
        data.export_song(key, out)
        raw = json.loads(out.read_text(encoding="utf-8"))
        self.assertEqual(raw["analysis"]["lyrics"][1]["start"], 3.5)
        self.assertEqual(raw["analysis"]["stem_method"], "spectral")
        self.assertEqual(raw["arrays"]["bands"], result["arrays"]["bands"].tolist())
        self.assertEqual(raw["timebase"]["frames_per_second"], 100)
        self.assertIsNotNone(learn.SongLearner().load(key))
        learn.SongLearner.forget_all()
        self.assertFalse(list(Path(learn.SONG_DIR).iterdir()))
        self.assertTrue(self.song.is_file() and out.is_file())
        self.assertIsNone(data.study(self.audio, 16000, result, True))
        self.assertFalse(list(Path(learn.SONG_DIR).iterdir()))

    def test_optional_failure_and_replaced_map(self):
        with patch("wled_audio.song_instruments.analyze", side_effect=ValueError("Invalid input")):
            key = data.import_song(self.song, False, lambda _: None)
        report, events = overview(key)
        self.assertFalse(list(Path(learn.SONG_DIR).glob("*.flac")))
        self.assertEqual(report["stage"], "Partial results")
        self.assertIn("Invalid input", report["errors"])
        self.assertTrue(events["notes"])
        result = data.read_map(key)
        result["meta"]["learned_at"] += 1
        learn.save_song(result)
        self.assertTrue(data.needs_study(result["meta"], False))
        self.assertFalse(data.read_study(result["meta"]))
        self.assertEqual(overview(key)[0]["stage"], "Replay to analyze")

    def test_live_and_complete_replay_backfill(self):
        lr, a = learn.SongLearner(), Analyzer(16000)
        lr.start_song("test", "Test", 0., a, True, 60)
        for _ in range(15):
            a.feed(self.audio)
        with patch("wled_audio.song_data.study") as study:
            lr.finish_song(a, [], a.bass_idx, a.treble_idx)
            lr.wait_saved()
            study.assert_called_once()
            self.assertEqual(len(study.call_args.args[0]), 60 * 16000)
            self.assertFalse(study.call_args.args[3])
        initial = lr.load("test")
        lr.keep_stems = True
        lr.start_song("test", "Test", 0., a, True, 60)
        self.assertFalse(lr.learning)  # avoid re-fetching an old map online
        self.assertIsNotNone(lr.rec)
        for _ in range(15):
            a.feed(self.audio)
        with patch("wled_audio.song_data.study") as study:
            lr.finish_song(a, [], a.bass_idx, a.treble_idx)
            lr.wait_saved()
            study.assert_called_once()
            self.assertTrue(study.call_args.args[3])
            self.assertEqual(initial.meta, study.call_args.args[2]["meta"])
        lr.start_song("test", "Test", 0., a, False, 60)
        self.assertIsNone(lr.rec)

    def test_play_along_backfills_only_missing_leads_on_a_verified_replay(self):
        rng = np.random.default_rng(42)
        lr, a = learn.SongLearner(), Analyzer(16000)
        wave = np.tile(self.audio, 16) * rng.uniform(.03, 1., 640).repeat(1600).astype(np.float32)
        lr.start_song("test", "Test", 0., a, True, 64)
        a.feed(wave)
        with patch("wled_audio.song_data.study"):
            lr.finish_song(a, [], a.bass_idx, a.treble_idx)
            lr.wait_saved()
        stored = lr.load("test")
        key, meta = stored.meta["key"], stored.meta
        base = dict(version=data.VERSION, learned_at=meta["learned_at"])
        study = dict(base, key=key, complete=True, drums=[dict(start=.2, end=.3, label="kick")],
                     notes=[dict(start=.1, end=1., midi=64)], lyrics=[dict(label="Hello")])
        data._write(data.path_for(key), study)
        data._write(data.path_for(key, ".ready.json"), dict(base, models={}))
        with (patch("wled_audio.song_stems._weights", return_value=self.folder / "model"),
              patch("wled_audio.song_models.available", return_value={}),
              patch("wled_audio.song_stems.separate", return_value=({}, "hdemucs_high")) as separate,
              patch("wled_audio.song_leads.extract", return_value=study["notes"]) as extract,
              patch("wled_audio.song_data.study") as full):
            for enabled, along in ((True, False), (False, True)):
                a.new_song()
                lr.start_song(key, "Test", 0., a, enabled, 64, play_along=along)
                self.assertIsNone(lr.rec)
            for audio in (wave[:16000*45], wave[::-1], wave):
                a.new_song()
                lr.start_song(key, "Test", 0., a, True, 64, play_along=True)
                self.assertIsNotNone(lr.rec)
                self.assertFalse(lr.learning)
                a.feed(audio)
                lr.finish_song(a, [], a.bass_idx, a.treble_idx)
                lr.wait_saved()
                if audio is not wave:
                    separate.assert_not_called()
                    self.assertEqual(data.read_study(meta), study)
            full.assert_not_called()
            extract.assert_called_once()
            self.assertEqual(data.read_study(meta), dict(study, melody=study["notes"]))
            self.assertEqual(meta, lr.load(key).meta)
            lr.start_song(key, "Test", 0., a, True, 64, play_along=True)
            self.assertIsNone(lr.rec)

    def test_leads_roundtrip_without_saved_audio_or_changes_to_drum_events(self):
        from wled_audio.musical_timeline import Timeline
        from tests.test_song_leads import tone

        sf.write(self.song, np.concatenate([tone(m, .5) for m in (60, 62, 65, 64)*2]), 16000)

        def stems(samples, sr):
            parts = {k: np.zeros_like(samples) for k in data.STEMS}
            parts["other"] = samples.copy()
            return parts, "hdemucs_high"

        with patch("wled_audio.song_stems.separate", side_effect=stems):
            key = data.import_song(self.song, False, lambda _: None)
            saved = learn.LearnedSong(learn.song_file(key))
            report = data.read_study(saved.meta)
            self.assertFalse(report["saved_stems"])
            self.assertFalse(any(data.stem_path(saved.meta, k).exists() for k in data.STEMS))
            line = Timeline.load(saved)
            self.assertTrue(line.melody.events)
            self.assertEqual({e.label for e in line.melody.events}, {"instrumental"})
            with patch("wled_audio.song_leads.extract", side_effect=ValueError("missing lead")):
                data.import_song(self.song, False, lambda _: None)
            fallback = data.read_study(data.read_map(key)["meta"])
            self.assertEqual(fallback["melody_error"], "missing lead")
            self.assertEqual(fallback["drums"], report["drums"])
            self.assertEqual(fallback["notes"], report["notes"])
            self.assertFalse(fallback["errors"])

    def test_do_not_transcribe_vocal_leakage(self):
        levels = dict(vocals=-75., other=-32., drums=-29., bass=-31.)
        info = dict(voices=[dict(label="Instrumental")], stem_method="hdemucs_high",
                    stem_levels=[dict(dbfs=levels)])
        self.assertFalse(data._voice_evidence(info))
        levels["vocals"] = -26.
        self.assertTrue(data._voice_evidence(info))

    def test_isolated_stems_override_false_mix_detections(self):
        parts = {k: self.audio.copy() for k in data.STEMS}
        parts["drums"] *= .002
        parts["bass"] *= .001
        parts["vocals"] *= .1  # audible leakage but no clear singer
        original = [dict(label="Vocal")]
        info = dict(voices=original, drums=[dict(label="tom")], groove=[dict(label="Swing")],
                    bassline=[dict(label="G2")], stem_method="hdemucs_high",
                    stem_levels=data._levels(parts, 16000))
        data._refine(info, parts, self.audio, 16000, {}, {})
        self.assertFalse(data._voice_evidence(info))
        self.assertEqual(info["mix_voices"], original)
        for field in ("drums", "groove", "bassline"):
            self.assertTrue(info["mix_" + field])
            self.assertFalse(info[field])

    def test_vocal_entry_with_soft_syllable_and_isolated_spike(self):
        parts = {k: self.audio.copy() for k in data.STEMS}
        gain = [0, .8, 0, 0, 0, 0, .4, .4, .12, .5, .5, .4, 0, 0, 0, 0]
        parts["vocals"] *= np.repeat(gain, 4000)
        voices = data._stem_voices(parts, 16000)
        self.assertEqual([(v["start"], v["end"]) for v in voices if v["label"] == "Vocal"],
                         [(1.5, 3.)])
        self.assertEqual(voices[0]["label"], "Instrumental")
        self.assertEqual(voices[-1]["end"], 4.)

    def test_interrupted_replay_and_imported_lyrics(self):
        key = data.import_song(self.song, False, lambda _: None)
        meta = data.read_map(key)["meta"]
        data.attach_lyrics(meta, "It's a new day")
        study = data.read_study(meta)
        study.update(complete=False, stage="Separating stems", updated=0)
        data._write(data.path_for(key), study)
        data.path_for(key, ".ready.json").unlink()
        self.assertTrue(data.needs_study(meta, False))
        report, events = overview(key)
        self.assertEqual(report["stage"], "Import again to finish")
        self.assertTrue(events["chords"])
        self.assertEqual(events["lyrics"][0]["label"], "It's a new day")

    def test_refined_tracks_keep_originals(self):
        parts = {k: self.audio.copy() for k in data.STEMS}
        observations = {"chords": [{"label": "original"}], "drums": [{"label": "mix kick"}],
                        "stem_levels": data._levels(parts, 16000)}
        parts["drums"] *= 0.
        data._refine(observations, parts, self.audio, 16000, {}, {})
        self.assertEqual(observations["mix_chords"][0]["label"], "original")
        self.assertEqual(observations["chords"][0]["label"], "C")
        self.assertEqual(observations["mix_drums"][0]["label"], "mix kick")
        self.assertFalse(observations["drums"])

    def test_cursor_keeps_simultaneous_notes(self):
        rows = [dict(start=0., end=1., label="A"), dict(start=1., end=2., label="B"),
                dict(start=1., end=2., label="C")]
        library = SongLibrary(None)
        library._events = {"notes": rows, "chords": rows[:1]}
        self.assertEqual(library.locate("notes", 1.4), 1)
        self.assertEqual(library.atTime(1.4)[0]["label"], "—")
        self.assertEqual(library.events("notes", 1, 1)[0]["label"], "B")

    @unittest.skipUnless((song_meaning._DIR / "tokenizer.json").exists(), "optional MiniLM model absent")
    def test_semantic_topics(self):
        lines = ("I cannot believe another word you say, all your promises were lies.\n"
                 "Ik verlang ernaar om thuis te komen waar ik hoor.\n"
                 "Los amigos bailan y celebran juntos toda la noche.")
        events = song_lyrics.from_text(lines, 30)["meaning"]
        self.assertEqual([e["themes"][0] for e in events], ["betrayal", "home and belonging", "celebration"])
        self.assertTrue(all(e["supporting_passage"] for e in events))
