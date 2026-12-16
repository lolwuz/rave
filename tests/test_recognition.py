"""Local song identification and playback. No Windows sessions, downloads or real songs."""
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from wled_audio import learn
from wled_audio.analysis import Analyzer, Features, NB
from wled_audio.fullsong import _title_ok
from wled_audio.nowplaying import NowPlaying, song_identity
from wled_audio.preview import PreviewSong, _same_release


SR = 48000


def track(seed):
    """Different melodies and fills over the same four-on-the-floor kick."""
    rng = np.random.default_rng(seed)
    t = np.arange(SR // 4) / SR
    song = []
    for k in range(16 * 4):
        pitch = rng.choice([110, 147, 165, 196, 220, 294, 330, 392, 440, 523, 659, 784])
        note = 2 * np.pi * t * pitch
        x = .18 * np.exp(-t * rng.uniform(4, 12)) * (np.sin(note) + .3 * np.sin(2 * note))
        if k % 2 == 0:
            x += .5 * np.exp(-t * 27) * np.sin(2 * np.pi * 60 * t - 15 * np.exp(-t * 60))
        if k % 4 == 2:
            x += .2 * np.exp(-t * 45) * rng.standard_normal(len(t))
        if rng.random() < .7:
            x += .04 * np.exp(-t * 99) * rng.standard_normal(len(t))
        song.append(x)
    return np.concatenate(song).astype(np.float32)


def analyze(audio):
    a = Analyzer(SR)
    a.recorder = rec = learn.Recorder("key", "Known song", 0)
    for i in range(0, len(audio), SR // 5):
        a.feed(audio[i:i + SR // 5])
    return rec


def song_data(rec, key="key"):
    n = rec.n
    meta = dict(key=key, title="Known song", version=learn.VERSION, pos0=0, bpm=120, seconds=n / 100,
                sections=[[0, 4, "breakdown"], [4, 8, "build"], [8, n / 100, "drop"]],
                drops=[8], movements=[], accents=[])
    arrays = dict(env=.5 * (rec.flux[:n] + rec.fkick[:n]), bands=rec.bands[:n], vol=rec.vol[:n],
                  flags=rec.flags[:n], kstr=rec.kstr[:n], inten=rec.vol[:n],
                  beats=np.arange(0, n / 100, .5), downbeats=np.arange(0, n / 100, 2))
    return dict(meta=meta, arrays=arrays)


class MetadataTests(unittest.TestCase):
    def test_select_release_instead_of_first_loose_search_result(self):
        self.assertTrue(_same_release("Band, Guest", "Home (feat. Guest)", "Band", "Home"))
        self.assertFalse(_same_release("Band", "Home", "Cover Band", "Home"))
        self.assertFalse(_same_release("Band", "Home", "Band", "Home Again"))
        self.assertFalse(_same_release("Band", "Home (Club Remix)", "Band", "Home"))
        self.assertFalse(_title_ok("Go", "Gone"))
        self.assertTrue(_title_ok("Go", "Band - Go (Official Video)"))
        self.assertEqual(song_identity("BandVEVO", "Home - 2025 Remaster"), ("Band", "Home - 2025 Remaster", True))
        self.assertEqual(song_identity("Label", "Band - Live Forever (Official Video)"), ("Band", "Live Forever", True))

    def test_stale_media_position_is_not_used_for_new_track(self):
        player = NowPlaying()
        player.playing, player.duration, player._pos = True, 60., 10.
        player._pos_wall = player._stale_wall = 10.
        with patch("wled_audio.nowplaying.time.time", return_value=15.0):
            self.assertIsNone(player.position())
            player._pos_wall = 13.
            self.assertEqual(player.position(), 12.)
            player._pos = 90.
            self.assertIsNone(player.position())


class StructureTests(unittest.TestCase):
    def test_fft_match_includes_both_ends(self):
        stored = np.random.default_rng(42).normal(size=16384)
        for i in (0, 1418, len(stored) - 500):
            live = stored[i:i + 500]
            where, score = learn._match(stored, live)
            self.assertEqual(where, i)
            self.assertAlmostEqual(score, 1.0, places=6)

    def test_encoder_delay_does_not_create_an_extra_intro_bar(self):
        rec = learn.Recorder("key", "Test", 0)
        rec.n = 4002
        rec.ldb[:rec.n], rec.bdb[:rec.n] = -20., -24.
        rec.ldb[:2] = rec.bdb[:2] = -90.
        grid = (np.arange(2, rec.n, 50), None, 50.)
        with patch.object(learn, "_model_grid", return_value=grid):
            song = learn.analyze(rec, slice(5), slice(17, NB), [])
        self.assertAlmostEqual(song["arrays"]["downbeats"][0], .02)
        self.assertEqual(song["meta"]["sections"], [[0., 40.02, "verse"]])

    def analyze_break(self, roll):
        rec = learn.Recorder("key", "Test", 0)
        rec.n = 4000
        rec.ldb[:rec.n] = -20
        rec.bdb[:rec.n] = -24
        rec.bdb[800:1600] = -45
        rec.flags[::50] = 2
        if roll:
            rec.flags[1200:1400:25] = 4
            rec.flags[1400:1600:12] = 4
        # Isolate structure from beat tracking. Bar spacing is exactly 2 s.
        grid = (np.arange(0, rec.n, 50), None, 50.)
        with patch.object(learn, "_model_grid", return_value=grid):
            return learn.analyze(rec, slice(5), slice(17, NB), [])

    def test_snare_roll_builds_even_with_flat_loudness(self):
        rolling = self.analyze_break(True)
        self.assertIn([12., 16., "build"], rolling["meta"]["sections"])
        self.assertEqual(rolling["meta"]["drops"], [16.])
        plain = self.analyze_break(False)
        self.assertNotIn("build", [s[2] for s in plain["meta"]["sections"]])
        # A flat recording should not flare at the beginning or end.
        self.assertEqual(len(np.unique(plain["arrays"]["inten"])), 1)


class RecognitionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        song = track(1)
        cls.known = analyze(song)
        cls.other = analyze(track(2))
        # Different gain, start position and alignment of FFT frames.
        cls.live = analyze(.3 * song[3 * SR + 223:])

    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        songs = patch.object(learn, "SONG_DIR", directory.name)
        songs.start()
        self.addCleanup(songs.stop)
        learn.save_song(song_data(self.known))

    def window(self, end, rec=None):
        rec = rec or self.live
        sl = slice(end - 600, end)
        return (.5 * (rec.flux[sl] + rec.fkick[sl])).astype(np.float32), rec.bands[sl] / np.float32(255)

    def test_gain_shift_and_shared_tempo(self):
        matcher = learn._LibraryMatcher()
        self.assertIsNone(matcher.find(*self.window(1043, self.other)))
        learn.save_song(song_data(self.other, "other"))
        for end in (725, 887, 1043, 1198):
            with self.subTest(end=end):
                song, t = matcher.find(*self.window(end))
                self.assertEqual(song.meta["key"], "key")
                self.assertAlmostEqual(t, 3 + end / 100, delta=.02)

    def test_ambiguous_audio_and_removed_entries(self):
        matcher = learn._LibraryMatcher()
        learn.save_song(song_data(self.known, "duplicate"))
        self.assertIsNone(matcher.find(*self.window(900)))
        learn.SongLearner.forget_all()
        self.assertIsNone(matcher.find(*self.window(900)))
        self.assertFalse(matcher._cache)

    def test_same_recording_under_multiple_titles_does_not_compete_with_itself(self):
        primary = song_data(self.known, "band - home")
        alternate = song_data(self.known, "channel - band - home (official audio)")
        primary["meta"]["yt"] = alternate["meta"]["yt"] = "same-source"
        learn.SongLearner.forget_all()
        learn.save_song(primary)
        learn.save_song(alternate)
        matcher = learn._LibraryMatcher()
        song, t = matcher.find(*self.window(900))
        self.assertEqual(song.meta["key"], "band - home")
        self.assertAlmostEqual(t, 12.0, delta=.02)
        # A separate encoding has the same music but slightly different padding.
        alternate["meta"]["yt"] = "other-source"
        for field in ("bands", "env"):
            alternate["arrays"][field] = np.roll(alternate["arrays"][field], 3, axis=0)
        learn.save_song(alternate)
        song, t = matcher.find(*self.window(900))
        self.assertAlmostEqual(t, 12.0, delta=.05)
        # Two versions sharing only the hook must stay ambiguous.
        alternate["arrays"]["env"][:680] = np.random.default_rng(42).normal(2, 8, 680)
        learn.save_song(alternate)
        self.assertIsNone(matcher.find(*self.window(900)))

    def test_repeated_passage_needs_a_unique_position(self):
        data = song_data(self.known)
        env, bands = self.window(700, self.known)
        for field in ("env", "bands"):
            x = data["arrays"][field].copy()
            x[800:1600] = x[:800]
            data["arrays"][field] = x
        learn.save_song(data)
        self.assertIsNone(learn._LibraryMatcher().find(env, bands))

    def test_coarse_index_agrees_with_direct_normalized_correlation(self):
        matcher = learn._LibraryMatcher()
        stored = matcher._coarse(song_data(self.known)["arrays"]["env"])
        live = matcher._coarse(self.window(900)[0][-500:])
        _, score = learn._match(stored, live)
        self.assertAlmostEqual(matcher._shortlist(live)[0][0], score, places=5)

    def test_silence_cannot_confirm_a_previous_search(self):
        learner, a = learn.SongLearner(), Analyzer(SR)
        learner.tick(0., a.oenv, None, False)
        learner._candidate = "key", 6., 9.
        learner._search_result = learner._generation, 7.3, "", (learner.load("key"), 10.3)
        for now, audible in [(7.4, False), (7.5, True)]:
            self.assertIsNone(learner.recognize(now, a.oenv, a.raw_ring, "", audible, a))
        self.assertIsNone(learner._candidate)
        self.assertIsNone(learner._search)
        self.assertIsNone(learner.sync)

    def test_two_consistent_windows_required_then_release_on_mismatch(self):
        learner, a = learn.SongLearner(), Analyzer(SR)
        raw = np.full((2, 600), -20.0)
        learner.tick(0, a.oenv, None, False)

        def listen(t, rec):
            a.oenv, a.band_ring = self.window(round(t * 100), rec)
            learner.tick(t, a.oenv, None, True, raw)
            return learner.recognize(t, a.oenv, raw, "", True, a)

        for t in (7.25, 8.6):
            self.assertIsNone(listen(t, self.live))
            learner._search.join(timeout=5)
        self.assertEqual(listen(8.61, self.live), ("key", "Known song"))
        self.assertTrue(learner.sync.locked)
        self.assertAlmostEqual(learner.sync.time(8.61), 11.61, delta=.02)
        for t in (9.2, 9.8, 10.4, 11., 11.6):
            result = listen(t, self.other)
        self.assertEqual(result, ("", ""))
        self.assertFalse(learner.recognized_title)

    def test_bad_player_hint_does_not_override_audio_forever(self):
        sy = learn.SongSync(learn.LearnedSong(learn.song_file("key")), started=0)
        for end in (700, 760, 820, 880, 940):
            now = end / 100
            sy.set_media(now, now, True)
            env, bands = self.window(end, self.other)
            sy.update(now, env, now, bands)
        self.assertFalse(sy.locked)
        sy.set_media(10., 10., True)
        env, bands = self.window(1000, self.known)
        sy.update(10., env, 10., bands)
        self.assertTrue(sy.locked)

    def test_correct_player_with_wrong_repeat_recovers_position(self):
        sy = learn.SongSync(learn.LearnedSong(learn.song_file("key")), started=0)
        for end in (760, 820, 880, 940):
            now = end / 100
            sy.set_media(now, now, True)
            env, bands = self.window(end)
            sy.update(now, env, now, bands)
        self.assertTrue(sy.locked)
        self.assertAlmostEqual(sy.time(now), now + 3., delta=.02)

    def repeated_passage(self):
        song = learn.LearnedSong(learn.song_file("key"))
        song.bands[800:] = song.bands[:800]
        song.env[800:] = song.env[:800]
        return song

    def test_audio_only_waits_through_identical_repeats(self):
        sy = learn.SongSync(self.repeated_passage(), started=0)
        for end in (600, 650, 700):
            env, bands = self.window(end, self.known)
            sy.update(end / 100, env, bands=bands)
        self.assertFalse(sy.locked)

    def test_audio_only_uses_the_melody_to_choose_between_repeats(self):
        song = self.repeated_passage()
        # First passage has identical attacks but different notes. The second
        # has the right notes, with more noise on the recorded attacks.
        song.bands[:800] = .55 * song.bands[:800] + .45 * self.other.bands[:800]
        song.env[800:] = .26 * song.env[:800] + .37 * (self.other.flux[:800] + self.other.fkick[:800])
        sy = learn.SongSync(song, started=0)
        for end in (600, 650):
            env, bands = self.window(end, self.known)
            sy.update(end / 100, env, bands=bands)
        self.assertTrue(sy.in_sync(6.5))
        self.assertAlmostEqual(sy.time(6.5), 14.5, delta=.02)

    def test_audio_only_stays_with_a_verified_repeat_when_drums_match_better_elsewhere(self):
        song = self.repeated_passage()
        song.bands[:800] = .55 * song.bands[:800] + .45 * self.other.bands[:800]
        song.env[800:] = .5 * song.env[:800] + .5 * np.roll(song.env[:800], 17)
        sy = learn.SongSync(song, started=0)
        sy.anchor_t, sy.anchor_wall, sy.conf = 8., 0., .9
        for end in (600, 650, 700, 750):
            env, bands = self.window(end, self.known)
            sy.update(end / 100, env, bands=bands)
        self.assertTrue(sy.in_sync(7.5))
        self.assertAlmostEqual(sy.time(7.5), 15.5, delta=.02)

    def test_nearby_audio_confirms_player_and_recovers_after_a_buffer_slip(self):
        sy = learn.SongSync(learn.LearnedSong(learn.song_file("key")), started=0)

        def listen(t, offset):
            sy.set_media(t, t + 5, True)
            env, bands = self.window(round((t + 5 + offset) * 100), self.known)
            sy.update(t, env, t + 5, bands)
            return sy.in_sync(t)

        self.assertFalse(listen(1.0, 0))
        self.assertTrue(listen(1.5, 0))
        self.assertFalse(listen(6., -.13))
        self.assertTrue(listen(6.5, -.13))
        self.assertAlmostEqual(sy.time(6.5), 11.37, delta=.015)
        self.assertLess(abs(sy.err_ms), 15.)

    def test_device_change_discards_old_result_and_recorder(self):
        learner, a, b = learn.SongLearner(), Analyzer(SR), Analyzer(44100)
        learner.start_song("unknown", "Unknown", 0, a, True)
        self.assertIsNotNone(a.recorder)
        previous = learner._generation
        learner.rebind(b)
        self.assertIsNone(a.recorder)
        self.assertIsNone(b.recorder)
        self.assertIs(learner._analyzer, b)
        self.assertFalse(learner.learning)
        learner.tick(20., b.oenv, None, False)
        # A previous device's worker finishes after the new input took over.
        learner._search_result = previous, 19.9, "", (learner.load("key"), 8.)
        self.assertIsNone(learner.recognize(20.1, b.oenv, b.raw_ring, "", True, b))
        self.assertIsNone(learner._candidate)

    def test_audio_only_pause_preserves_latest_time(self):
        sy = learn.SongSync(learn.LearnedSong(learn.song_file("key")))
        sy.anchor_t, sy.anchor_wall = 9., 0.
        sy.set_media(.45, None, False)
        sy.freeze(1.)
        sy.set_media(1., None, True)
        self.assertAlmostEqual(sy.time(1.), 9.45)

    def test_player_position_can_disappear_without_losing_confirmed_sync(self):
        sy = learn.SongSync(learn.LearnedSong(learn.song_file("key")))
        sy.set_media(9., 7., True)
        sy.conf, sy.offset = .85, .042
        sy.set_media(9.1, None, True)
        self.assertTrue(sy.locked)
        self.assertAlmostEqual(sy.time(9.25), 7.292)

    def test_stale_advancing_timeline_does_not_flash_during_silence(self):
        learner, a = learn.SongLearner(), Analyzer(SR)
        learner.start_song("key", "Known song", 10., a, False)
        learner.song.vol[:] = 200
        learner.song.vol[900:1000] = 0
        learner.tick(0., a.oenv, 10., True, quiet_hops=100)
        self.assertTrue(learner.sync.playing)   # quiet passage is in the recording
        learner.tick(.25, a.oenv, 10.25, True, quiet_hops=125)
        self.assertFalse(learner.sync.playing)
        self.assertFalse(learner.features(Features(), .25, .01, 0, None).learned)
        learner.tick(.5, a.oenv, 10.5, True, quiet_hops=0)
        self.assertTrue(learner.sync.playing)

    def test_paused_player_allows_recognition_of_other_audio(self):
        learner, a = learn.SongLearner(), Analyzer(SR)
        learner.start_song("key", "Known song", 10., a, False)
        learner.tick(0, a.oenv, 10., False)
        a.raw_ring[:] = -20.
        for t in (7.25, 8.6):
            a.oenv, a.band_ring = self.window(round(t * 100))
            learner.tick(t, a.oenv, 10., False)
            self.assertIsNone(learner.recognize(t, a.oenv, a.raw_ring, "Known song", True, a))
            learner._search.join(timeout=5)
        self.assertEqual(learner.recognize(8.61, a.oenv, a.raw_ring, "Known song", True, a),
                         ("key", "Known song"))
        self.assertAlmostEqual(learner.sync.time(8.61), 11.61, delta=.02)

    def test_quantized_beat_times_keep_phase_and_a_steady_tempo(self):
        data = song_data(self.known)
        grid = np.round(np.arange(32) * 60 / 128 * 50) / 50
        data["arrays"].update(beats=grid, downbeats=grid[::4])
        pv = PreviewSong(data, {})
        pv.set_pos0(0)
        learner = learn.SongLearner()
        learner.preview, learner.preview_sync = pv, learn.SongSync(pv)
        learner.preview_sync.set_media(0, 0, True)
        for t in grid[1:21]:
            f = learner.features(Features(), t, .01, 0, (slice(4), slice(4, 15), slice(15, NB)))
            self.assertTrue(f.beat)
            self.assertAlmostEqual(f.beat_phase, 0., places=4)
            self.assertAlmostEqual(f.bpm, 128., delta=.5)

    def test_preview_follows_sections_and_fires_each_hit_once(self):
        data = song_data(self.known)
        data["arrays"]["flags"] = np.zeros(self.known.n, np.uint8)
        data["arrays"]["flags"][800] = 3
        pv = PreviewSong(data, {})
        pv.set_pos0(12)
        learner = learn.SongLearner()
        learner.preview, learner.preview_sync = pv, learn.SongSync(pv)
        learner.preview_sync.set_media(19, 19, True)

        def frame(t):
            return learner.features(Features(), t, .007, 0, (slice(4), slice(4, 15), slice(15, NB)))

        build = frame(19.)
        self.assertEqual((build.role, build.next_role, build.drop_in), ("build", "drop", 1.))
        drop = frame(20.)
        self.assertTrue(drop.kick and drop.beat and drop.downbeat and drop.drop)
        self.assertEqual((drop.role, drop.bar_beat, drop.beat_phase, drop.phrase_bar), ("drop", 0, 0., 0))
        self.assertFalse(frame(20.007).kick)
        corrected = frame(19.999)
        self.assertFalse(corrected.beat)
        self.assertEqual(corrected.role, "drop")
        self.assertFalse(frame(20.003).drop)
