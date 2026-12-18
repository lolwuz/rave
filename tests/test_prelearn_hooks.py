"""First-play hooks use verified audio in the isolated whole-song worker."""
from collections import deque
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np

from tests.test_recognition import analyze, song_data, track, SR
from wled_audio import fullsong, learn, song_data as data
from wled_audio.engine import Engine
from wled_audio.game import build_chart
from wled_audio.musical_timeline import Timeline


class PrelearnTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.enterContext(patch.object(learn, "SONG_DIR", tmp.name))
        self.enterContext(patch("wled_audio.song_stems._weights", return_value="model"))
        self.audio = track(7)
        self.result = song_data(analyze(self.audio))
        self.meta = self.result["meta"]
        self.meta.update(yt="zyxwvutsrqp", learned_at=17.)
        self.fetch = self.enterContext(patch.object(fullsong, "fetch_full",
                                                   return_value=(self.audio, dict(exact=True, video_id=self.meta["yt"]))))
        self.separate = self.enterContext(patch("wled_audio.song_stems.separate", side_effect=self.stems))
        self.notes = [dict(start=i*.4, end=i*.4+.3, midi=m, confidence=.9, label="instrumental")
                      for i, m in enumerate([60, 62, 65, 64]*2)]
        self.enterContext(patch("wled_audio.song_leads.extract", return_value=self.notes))
        self.enterContext(patch.object(fullsong, "_candidates", return_value=[]))
        self.enterContext(patch("wled_audio.preview.fetch_preview", return_value=None))
        self.messages = []

    def stems(self, audio, sr, *, on_leads):
        np.testing.assert_array_equal(audio, self.audio)
        self.assertEqual(sr, SR)
        on_leads(self.notes[:4])
        return {name: np.zeros_like(audio) for name in data.STEMS}, "hdemucs_high"

    def receive(self, learned_at, notes):
        self.assertEqual(learned_at, self.meta["learned_at"])
        self.messages.append(len(notes))

    def existing(self):
        learn.save_song(self.result)
        base = dict(version=data.VERSION, learned_at=17.)
        data._write(data.path_for("key", ".ready.json"), dict(base, models={}))
        data._write(data.path_for("key"), dict(base, key="key", complete=True,
                    drums=[dict(start=.3, end=.5, label="snare")], lyrics=[dict(start=1., end=2., label="Hello")]))
        return learn.LearnedSong(learn.song_file("key"))

    def test_new_song_uses_the_same_download_before_other_analysis(self):
        def rhythm(*args):
            self.assertEqual(self.messages, ["map", 4, 8])
            return {}

        with (patch.object(fullsong, "learn_full", return_value=(self.result, "")),
              patch("wled_audio.song_rhythm.analyze", side_effect=rhythm),
              patch("wled_audio.song_harmony.analyze", return_value={}),
              patch("wled_audio.song_instruments.analyze", return_value={}),
              patch("wled_audio.song_models.available", return_value={})):
            ok, _ = fullsong.prelearn("key", "Artist", "Song", "Known song", 16., Mock(),
                                     lambda: None, lambda: None, mapped=lambda: self.messages.append("map"),
                                     leads=self.receive)
        self.assertTrue(ok)
        self.fetch.assert_called_once()
        self.separate.assert_called_once()
        study = data.read_study(self.meta)
        self.assertFalse(study["errors"])
        self.assertEqual(study["melody"], self.notes)
        self.assertFalse(data.needs_melody(self.meta))

    def test_existing_song_gains_only_the_melody_and_does_not_download_twice(self):
        song = self.existing()
        before = data.read_study(self.meta)
        args = ("key", 17., "Artist", "Song", 16., Mock(), self.receive)
        self.assertTrue(fullsong.prelearn_hooks(*args)[0])
        self.assertEqual(self.messages, [4, 8])
        self.assertEqual(data.read_study(self.meta), dict(before, melody=self.notes))
        self.assertEqual(len(Timeline.load(song).melody.events), 8)
        self.assertFalse(fullsong.prelearn_hooks(*args)[0])
        self.fetch.assert_called_once()
        self.separate.assert_called_once()

    def test_old_lead_timing_can_refresh_without_replacing_the_study(self):
        song = self.existing()
        marker = data.path_for("key", ".ready.json")
        data._write(marker, dict(data._read(marker), melody=True))
        old = dict(data.read_study(self.meta), melody=self.notes[:2])
        data._write(data.path_for("key"), old)
        self.assertTrue(data.needs_melody(self.meta))
        with patch("wled_audio.song_leads.extract", return_value=[]):
            self.assertFalse(data.add_melody(song, self.audio, SR, Mock()))
        self.assertEqual(data.read_study(self.meta), old)
        self.assertTrue(data.add_melody(song, self.audio, SR, Mock()))
        self.assertEqual(data.read_study(self.meta), dict(old, melody=self.notes))
        self.assertFalse(data.needs_melody(self.meta))

    def test_wrong_version_wrong_song_and_imported_file_are_never_published(self):
        self.existing()
        args = ("Artist", "Song", 16., Mock(), self.receive)
        self.assertFalse(fullsong.prelearn_hooks("key", 18., *args)[0])
        self.fetch.assert_not_called()
        self.fetch.return_value = track(83), dict(exact=True, video_id=self.meta["yt"])
        self.assertFalse(fullsong.prelearn_hooks("key", 17., *args)[0])
        self.meta["source"] = "file"
        learn.save_song(self.result)
        self.assertFalse(fullsong.prelearn_hooks("key", 17., *args)[0])
        self.fetch.assert_called_once()
        self.separate.assert_not_called()
        self.assertNotIn("melody", data.read_study(self.meta))
        self.assertFalse(self.messages)

    def test_prepare_from_song_data_is_opt_in_and_waits_for_current_playback(self):
        from wled_audio.bridge_songs import SongLibrary, overview

        self.existing()
        lib = SongLibrary(None)
        lib._report, _ = overview("key")
        self.assertTrue(lib.report["canPrepareHooks"])
        lib.backend = SimpleNamespace(settings=dict(learn_songs=True, prelearn_full=False), engine=Mock())
        with (patch.object(lib, "_load", side_effect=lambda key, action, rescan: action()),
              patch.object(fullsong, "available", return_value=(True, "")),
              patch.object(fullsong, "_latest", ["playing"]),
              patch.object(fullsong.FullSongWorker, "_run_process", return_value=(True, "ready")) as run):
            lib.prepareHooks()
            run.assert_not_called()
            lib.backend.settings["prelearn_full"] = True
            lib.prepareHooks()
            run.assert_called_once()
            self.assertEqual(fullsong._latest, ["playing"])

    def test_engine_handles_mid_song_start_and_stale_worker_results(self):
        song = self.existing()
        e = Engine.__new__(Engine)
        e._song_key, e._lead_events = "key", deque(maxlen=1)
        e.game = SimpleNamespace(on=True, mode="kit")
        e.learner = SimpleNamespace(song=song)
        e.nowplaying = SimpleNamespace(duration=16.)
        e._pending_hooks = song, "Artist", "Song", None
        e.s = dict(prelearn_full=True, learn_songs=True)
        with patch.object(fullsong, "FullSongWorker") as worker:
            e._prepare_hooks()
            e.game.mode = "along"
            for flag in ("prelearn_full", "learn_songs"):
                e.s[flag] = False
                e._prepare_hooks()
                e.s[flag] = True
            worker.assert_not_called()
            e._prepare_hooks()
            e._prepare_hooks()
            worker.return_value.start.assert_called_once()
            self.assertEqual(worker.call_args.kwargs["hooks_at"], 17.)
            receive = worker.call_args.kwargs["leads_cb"]
            receive("other", 17., self.notes)
            self.assertFalse(e._lead_events)
            receive("key", 16., self.notes)
            e._apply_leads()
            self.assertFalse(hasattr(song, "hook_track"))
            receive("key", 17., self.notes)
            e._apply_leads()
        self.assertIs(e.learner.song, song)
        chart = build_chart(song, mode="along")
        np.testing.assert_array_equal(chart.pitch, [60, 62, 65, 64]*2)
