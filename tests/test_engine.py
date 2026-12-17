"""Exercise the path from PCM to synchronized frames. Never start devices or workers."""
import tempfile
import time
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from wled_audio import learn
from wled_audio.analysis import Analyzer
from wled_audio.audio import RingBuffer
from wled_audio.engine import DEFAULTS, Engine
from wled_audio.genre import GenreResult
from wled_audio.palettes import PALETTES
from wled_audio.visualizer import VisState
from tests.test_recognition import SR, analyze, song_data, track


class EngineTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        for target, value in (("wled_audio.learn.SONG_DIR", directory.name),
                              ("wled_audio.game.Game._recover_volume", lambda self: None),
                              ("wled_audio.theme.ThemeStore.put", lambda *args: None),
                              ("wled_audio.theme.ThemeStore.get", lambda *args: None)):
            p = patch(target, value)
            p.start()
            self.addCleanup(p.stop)
        self.e = e = Engine(dict(DEFAULTS, source="music", streaming=False, prelisten=False,
                                 online_genres=False, midi=False, use_ai=False))
        e.capture = SimpleNamespace(rate=SR, ring=RingBuffer(12 * SR), pan=0.0)
        e.analyzer = Analyzer(SR)
        self.now = time.perf_counter()
        self.vis = VisState()
        self.vis.source = e.vis_frames

    def tick(self, samples):
        self.e.capture.ring.write(samples)
        dt = len(samples) / SR
        self.now += dt
        self.e._tick(self.now, dt)
        self.vis.pull()

    def test_recognize_without_title_then_play_the_mapped_drop(self):
        x = track(1)
        data = song_data(analyze(x))
        data["meta"]["genre"] = "edm"
        learn.save_song(data)
        for i in range(0, 9 * SR, SR // 60):
            self.tick(x[i:i + SR // 60])
            job = self.e.learner._search
            if job is not None:
                job.join(timeout=2)
        self.assertEqual(self.e._song_key, "key")
        self.assertEqual(self.vis.title, "Known song")
        self.assertEqual(self.vis.drops, 1)
        self.assertEqual(self.vis.role, "drop")
        self.assertTrue(self.e.features.learned)
        self.assertEqual(self.e.genre.tracker.result.source, "learned")
        self.e._start_song("", "")
        self.assertEqual(self.e.genre.tracker.result.updated, 0)
        self.assertNotEqual(self.e.genre.tracker.result.source, "learned")

    def test_timing_offset_applies_to_the_frame_and_its_cues_together(self):
        self.e.s.update(sync_ms=120, learn_songs=False)
        x = np.ones(800, np.float32) * .1
        self.tick(x)
        first = self.e.features
        self.assertFalse(self.vis.fed)
        first_rgb = self.e._delay[0][1]["rgb"].copy()
        self.assertFalse(self.e.frame.any())
        for _ in range(6):
            self.tick(x)
        self.assertAlmostEqual(self.vis.fed, self.now + (-self.e.lead - .1))
        np.testing.assert_array_equal(self.e.frame, (255 * first_rgb).astype(np.uint8))
        self.assertEqual(self.vis.phase, first.beat_phase)
        self.assertEqual(self.vis.role, self.e.director.role)

    def test_delayed_visual_frame_carries_its_own_palette_through_a_fade(self):
        self.e.s.update(sync_ms=120, learn_songs=False, brightness=.13)
        first = PALETTES["fire"].blend(PALETTES["ocean"], .23)
        x = np.full(SR // 60, .12, np.float32)
        with patch.object(self.e.director, "_current_palette", return_value=first):
            self.tick(x)
        self.assertFalse(self.vis.fed)
        with patch.object(self.e.director, "_current_palette", return_value=PALETTES["ocean"]):
            for _ in range(6):
                self.tick(x)
            np.testing.assert_array_equal(self.vis.data[2, :, :3], (first.lut * 255).astype(np.uint8))
            np.testing.assert_allclose(self.vis.roles, first.roles ** 2.2)
            self.tick(x)
            np.testing.assert_array_equal(self.vis.data[2, :, :3], (PALETTES["ocean"].lut * 255).astype(np.uint8))

    def test_quiet_music_moves_the_picture_under_a_soft_lighting_scene(self):
        self.e.s.update(speed=1.5, learn_songs=False, sync_ms=0)
        self.e.director.scene = "ambient"
        audio = track(1) * .075
        normal = VisState()
        for i in range(0, 3 * SR, SR // 60):
            self.e.capture.ring.write(audio[i:i + SR // 60])
            self.now += 1 / 60
            self.e._tick(self.now, 1 / 60)
            t, frame, top, f, hit, show = self.e.vis_frames[-1]
            normal.push(t, frame, top, f, hit, dict(show, speed=1.))
            self.vis.pull()
        self.assertTrue(self.vis.calm)
        self.assertFalse(self.vis.strobe)
        self.assertGreater(self.vis.drift[3], 1.)
        np.testing.assert_allclose(self.vis.drift, normal.drift * 1.5, rtol=1e-5)
        self.assertAlmostEqual(self.vis.camera.distance, 1.5 * normal.camera.distance, places=5)

    def test_learned_show_keeps_real_drums_and_delays_the_complete_frame(self):
        x = track(1)
        data = song_data(analyze(x))
        data["arrays"]["flags"][:] = 0  # old map with missing percussion
        learn.save_song(data)
        e = self.e
        e.s.update(sync_ms=120, learn_songs=False)
        e.nowplaying.title, e.nowplaying.playing = "key", True
        e.nowplaying.position = lambda: self.now - start
        e._song_event = ("key", "Known song")
        start = self.now
        kicks, flashes = [], []
        for i in range(0, 9 * SR, SR // 60):
            last = self.vis.kick_t
            self.tick(x[i:i + SR // 60])
            if e.features.learned and e.features.kick:
                kicks.append(self.now)
            if last != self.vis.kick_t:
                flashes.append(self.vis.kick_t)
        self.assertGreaterEqual(len(kicks), 5)
        for t in kicks:
            if t - e.lead < self.now - .02:
                self.assertAlmostEqual(min(abs(v - (t - e.lead)) for v in flashes), 0.)
        self.assertEqual(self.vis.drops, 1)
        self.assertAlmostEqual(self.vis.drop_t - start, 8. - e.lead, delta=.02)

    def test_result_from_the_previous_song_is_ignored(self):
        e = self.e
        tr = e.genre.tracker
        e.capture.ring.write(np.ones(4 * SR, np.float32) * .05)
        e.analyzer.silent = False
        tr.song_start = time.time() - 4
        e.genre.use_ai = True
        e.genre.classifier = SimpleNamespace(available=True, sample_rate=SR, window_seconds=4,
                                            predict=lambda x: tr.song_changed(),
                                            interpret=lambda p: GenreResult(scores={"edm": 1.0}, music_p=1.0,
                                                                            evidence=1.0, source="ai"))
        e.genre.step()
        self.assertEqual(tr.song_results, [])
        self.assertEqual(tr.result.genre, "none")
