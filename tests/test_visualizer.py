"""Check musical timing before the Direct3D passes, without a display or player."""
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from wled_audio.analysis import Features
from wled_audio.bridge import Backend, EXTRA_DEFAULTS
from wled_audio.vis_controller import VisController, auto_look
from wled_audio.visualizer import CALM_LOOKS, LOOK_KEYS, UBUF_SIZE, Pipeline, VisState, WallShow


class VisualizerTests(unittest.TestCase):
    def setUp(self):
        self.st = VisState()
        self.frame = np.full((60, 3), 140, np.uint8)

    def push(self, t, role="verse", seed=5, **kwargs):
        f = Features(silent=False, beat_conf=1, **kwargs)
        self.st.push(t, self.frame, None, f, 0, dict(role=role, seed=seed, genre="edm"))

    def uniforms(self, t):
        data = self.st.uniforms(t, 1 / 60, (1280, 720), (1280, 720), LOOK_KEYS.index("arena"),
                                False, 1, 1, False)
        self.assertEqual(len(data), UBUF_SIZE)
        return np.frombuffer(data, np.float32)

    def test_build_and_impact_match_the_director_on_both_displays(self):
        st = self.st
        f = Features(silent=False, beat_lock=True, beat_phase=0.95)
        st.push(10, self.frame, None, f, 0, dict(role="build", seed=3, build=0.91, breath=0.83))
        a = self.uniforms(10)
        np.testing.assert_array_equal(a, self.uniforms(10))
        self.assertAlmostEqual(a[58], 0.91)
        self.assertAlmostEqual(a[149], 0.83)
        f = Features(silent=False, beat_lock=True, kick=True, kick_strength=0.6,
                     beat_count=1, beat=True, drop=True, downbeat=True)
        st.push(10.02, self.frame, None, f, 0, dict(role="drop", seed=3, impact=1.0))
        b = self.uniforms(10.02)
        self.assertEqual(b[58], 0)
        np.testing.assert_array_equal(b[148:150], [1, 0])
        np.testing.assert_array_equal(b[8:11], [0, 0, 0])
        self.assertAlmostEqual(b[153], 0.48)
        self.assertEqual(st.drops, 1)

    def test_first_hit_after_silence_reaches_both_displays_immediately(self):
        self.push(1., kick=True, kick_strength=.8, onset=True, onset_strength=.9)
        u = self.uniforms(1.)
        self.assertGreater(u[103], .8)
        self.assertGreater(u[156], .8)
        self.assertGreater(u[157], .8)
        np.testing.assert_array_equal(u, self.uniforms(1.))
        self.assertLess(self.uniforms(1.1)[157], .45)
        self.push(1.12, snare=True)
        self.assertGreater(self.uniforms(1.12)[158], .9)
        self.push(1.13, seed=7)
        np.testing.assert_array_equal(self.uniforms(1.13)[156:], 0)

    def test_band_attack_and_waveform_can_move_the_rig_without_a_beat(self):
        f = Features(silent=False, beat_lock=False)
        f.bands_fast[6:16] = .65
        x = np.zeros(1536, np.float32)
        x[-320:] = .075
        self.st.push(1., self.frame, None, f, 0, dict(wave=x))
        first = self.uniforms(1.)
        self.assertGreater(first[157], .8)
        self.assertGreater(first[159], .8)
        self.assertEqual(first[156], 0.)
        np.testing.assert_array_equal(first[8:12], 99)
        for i in range(1, 31):
            self.st.push(1. + i / 60, self.frame, None, f, 0, dict(wave=np.ones_like(x) * .075))
        self.assertLess(self.uniforms(1.5)[156:].max(), .03)

    def test_calm_reduces_the_new_motion_and_non_music_disables_it(self):
        f = Features(silent=False, kick=True, kick_strength=1., snare=True)
        self.st.push(1., self.frame, None, f, 0, dict(calm=True))
        self.assertLessEqual(self.uniforms(1.)[156:].max(), .31)
        self.st.push(1.02, self.frame, None, f, 0, dict(music=False))
        np.testing.assert_array_equal(self.uniforms(1.02)[156:], 0.)

    def test_quiet_intro_does_not_drive_full_motion_with_full_agc_meters(self):
        show = dict(role="intro", audio_driven=True)
        for rank in (-1., .08):
            st = self.st = VisState()
            f = Features(silent=False, level_db=-35., volume=.99, song_energy=rank,
                         bands_fast=np.ones(24), onset=True, onset_strength=1.)
            st.push(1., self.frame, None, f, 0., show)
            self.assertLess(self.uniforms(1.)[157], .4)
            self.assertGreater(self.uniforms(1.)[91], 0.)
            # A quiet rank in an older map may never hold back a real kick.
            f.level_db, f.kick, f.kick_strength = -14., True, 1.
            st.push(1.017, self.frame, None, f, 0., show)
            np.testing.assert_allclose(self.uniforms(1.017)[[91, 156]], 1.)

    def test_silence_releases_the_picture_even_while_the_tracker_coasts(self):
        show = dict(role="verse", audio_driven=True)
        self.st.push(.9, self.frame, None, Features(), 0., show)
        self.assertEqual(self.uniforms(.9)[91], 0.)
        f = Features(silent=False, level_db=-12., beat=True, beat_lock=True)
        self.st.push(1., self.frame, None, f, 0., show)
        f.level_db = -120.
        for i in range(1, 21):
            self.st.push(1 + i / 60, self.frame, None, f, 0., show)
        self.assertEqual(self.st.beat_t, 1.)
        u = self.uniforms(1.34)
        self.assertEqual(u[91], 0.)
        np.testing.assert_array_equal(u[156:], 0.)
        # A non-audio source or a manual override can illuminate a silent room.
        self.st.push(1.36, self.frame, None, f, 0., dict(audio_driven=False))
        self.assertEqual(self.uniforms(1.36)[91], 1.)

    def test_quiet_recording_keeps_its_dynamics(self):
        show = dict(role="verse", audio_driven=True)
        f = Features(silent=False, level_db=-47.)
        for i in range(60):
            self.st.push(1. + i / 60, self.frame, None, f, 0., show)
        self.assertLess(self.uniforms(1.99)[91], .15)
        f.level_db, f.kick, f.kick_strength = -33., True, 1.
        self.st.push(2., self.frame, None, f, 0., show)
        self.assertGreater(self.uniforms(2.)[156], .9)

    def test_song_change_clears_echoes_and_does_not_invent_a_pulse(self):
        self.push(1, "drop", beat=True, kick=True, drop=True, snare=True, beat_count=13)
        self.frame.fill(0)
        self.push(1.02, seed=18, beat_count=30, beat_phase=.3)
        self.assertFalse(self.st.hist[..., :3].any())
        u = self.uniforms(1.02)
        np.testing.assert_array_equal(u[8:12], [99] * 4)
        self.assertEqual(u[60], 99)
        self.assertAlmostEqual(self.st.beat_at(1.02), 30.3)

    def test_meter_and_unlocked_pulses(self):
        for beat in range(10):
            t = 10 + beat * .5
            self.push(t, beat=True, beat_count=beat, downbeat=beat % 3 == 0, bar_beat=beat % 3)
        self.assertAlmostEqual(self.st.bar_at(t), 3)
        self.assertEqual(self.st._bar_len, 3)
        self.push(15, beat=True, beat_count=10, beat_lock=False)
        self.assertEqual(self.st.beat_t, 14.5)
        self.push(15.1, kick=True, beat_count=10, beat_lock=False)
        self.assertEqual(self.st.beat_t, 15.1)

    def test_missing_downbeat_keeps_the_shader_clock_moving(self):
        # A locked 120 BPM beat continues while the bar marker at beat 4 is lost.
        for frame in range(301):
            beat, part = divmod(frame, 30)
            t = 10 + frame / 60
            self.push(t, beat=part == 0, beat_count=beat, beat_phase=part / 30,
                      downbeat=part == 0 and beat in (0, 8), bar_beat=beat % 4)
            self.assertAlmostEqual(self.uniforms(t)[152], frame / 120, places=6)
            self.assertEqual(self.st._bar_len, 4)
            self.assertEqual(self.st.down_t, 10 if beat < 8 else 14)

    def test_missing_downbeat_keeps_the_learned_meter(self):
        # A missed marker is not a switch from 3/4 to a six-beat bar.
        for beat in range(13):
            t = 10 + beat * .5
            self.push(t, beat=True, beat_count=beat, downbeat=beat in (0, 3, 9, 12), bar_beat=beat % 3)
            if beat >= 3:
                self.assertEqual(self.st._bar_len, 3)
                self.assertAlmostEqual(self.st.bar_at(t), beat / 3)

    def test_longer_bar_rejoins_the_grid_without_reversing(self):
        positions = []
        for beat in range(11):
            t = 10 + beat * .5
            self.push(t, beat=True, beat_count=beat, downbeat=beat % 5 == 0)
            positions.append(self.st.bar_at(t))
        self.assertTrue(np.all(np.diff(positions) > 0))
        self.assertEqual(self.st._bar_len, 5)
        self.assertAlmostEqual(positions[-1], 2)

    def test_scope_carries_the_contour_with_each_led_row_and_clears_on_seek(self):
        st = self.st
        wave = np.sin(np.arange(1536) * 0.017).astype(np.float32)
        st.rows = st.H - 1
        st.push(1, self.frame, None, Features(silent=False), 0, dict(wave=wave, seed=5))
        captured = st.data[3, :, 1].copy()
        self.assertGreater(np.ptp(captured), 100)
        self.push(1 + 1 / 60)
        np.testing.assert_array_equal(st.hist[-1, :, 3], captured)
        np.testing.assert_array_equal(st.hist[-1, :len(self.frame), :3], self.frame)
        self.assertTrue((st.hist[0, :, 3] == 128).all())
        self.push(1 + 2 / 60, beat_count=9)
        self.assertTrue((st.hist[..., 3] == 128).all())

    def test_scope_keeps_the_phase_of_a_held_note_but_follows_new_audio(self):
        x = np.arange(1536, dtype=np.float32) * (np.pi * 2 / 48000)
        def display(t, freq, offset=0):
            wave = .4 * np.sin(x * freq + offset) + .1 * np.sin(x * freq * 4 + offset * 4)
            self.st.push(t, self.frame, None, Features(silent=False), 0, dict(wave=wave))
            return self.st.data[3, :, 0].astype(float)

        initial = display(1., 440)
        changed_phase = display(1.02, 440, 2.2)
        self.assertGreater(np.corrcoef(initial, changed_phase)[0, 1], .98)
        self.assertLess(self.st.data[3, :, 1].std(), changed_phase.std())
        self.assertLess(abs(np.corrcoef(initial, display(1.04, 710))[0, 1]), .15)
        self.push(1.06, beat_count=1)
        self.assertTrue(np.all(self.st.data[3, :, :2] == 128))

    def auto_controller(self):
        # Construct only the controller's look state, without a QWindow.
        settings = {"vis_auto": True, "vis_look": "stage"}
        backend = SimpleNamespace(settings=settings, put=settings.__setitem__)
        with (patch("wled_audio.vis_controller.VisWindow"), patch("wled_audio.vis_controller.QGuiApplication"),
              patch.object(VisController, "_fill_displays")):
            ctl = VisController(backend)
        ctl.state = self.st
        return ctl

    def test_map_shortcut_toggles_the_saved_setting(self):
        ctl = self.auto_controller()
        self.assertFalse(EXTRA_DEFAULTS["vis_song_map"])
        ctl.toggle_song_map()
        self.assertTrue(ctl.settings["vis_song_map"])
        ctl.toggle_song_map()
        self.assertFalse(ctl.settings["vis_song_map"])

    def test_song_map_tracks_sync_without_a_home_page(self):
        song = SimpleNamespace(pos0=10, end=130)
        sync = SimpleNamespace(locked=False, time=lambda now: 70)
        learner = SimpleNamespace(song=song, sync=sync)
        theme = SimpleNamespace(group_palettes={}, palette="neon")
        engine = SimpleNamespace(learner=learner, director=SimpleNamespace(theme=theme))
        backend = SimpleNamespace(engine=engine, settings={"source": "both"}, _timeline=None,
                                  vis=SimpleNamespace(state=self.st))

        def refresh():
            Backend._refresh_map(backend, Features(), overlay=True)
            return self.uniforms(10)[[95, 99]]  # opacity, playhead

        self.assertEqual(self.uniforms(10)[95], 0)
        np.testing.assert_array_equal(refresh(), [1, -1])
        first = self.st.timeline
        sync.locked = True
        np.testing.assert_array_equal(refresh(), [1, .5])
        self.assertIs(first, self.st.timeline)
        sync.time = lambda now: 160
        self.assertAlmostEqual(refresh()[1], first.overlay_x(song.end))
        theme.group_palettes["1"] = "fire"
        refresh()
        self.assertIsNot(first, self.st.timeline)
        backend.settings["source"] = "screen"
        self.assertEqual(refresh()[0], 0)
        backend.settings["source"] = "music"
        self.assertEqual(refresh()[0], 1)
        learner.song = None
        self.assertEqual(refresh()[0], 0)

    def test_auto_returns_to_a_long_verse_after_the_drop_hold(self):
        ctl = self.auto_controller()
        for beat in range(17):
            now = 10 + beat * .5
            role = "drop" if beat < 8 else "verse"
            # The last beat slows down. Four bars still end on beat 16.
            self.push(now, role, beat=True, beat_count=beat, downbeat=beat % 4 == 0,
                      bpm=114 if beat == 16 else 120, bar_beat=beat % 4, drop=beat == 0,
                      part_len=16, part_left=16 - beat * .5)
            look, mix, _ = ctl.look_state(now)
            self.assertEqual(LOOK_KEYS[look], auto_look(self.st, "verse" if beat == 16 else "drop"))
        self.assertEqual(mix, 0)
        look, light, _ = ctl.look_state(18.55)
        self.assertEqual((LOOK_KEYS[look], light), (auto_look(self.st, "verse"), 1))

    def test_same_scenery_does_not_restart_the_auto_hold(self):
        ctl = self.auto_controller()
        for beat in range(21):
            t = 10 + beat * .5
            role = {3: "build", 5: "chorus"}.get(beat // 4, "verse")
            self.push(t, role, beat=True, beat_count=beat, downbeat=beat % 4 == 0, bar_beat=beat % 4)
            look, _, _ = ctl.look_state(t)
        self.assertEqual(LOOK_KEYS[look], auto_look(self.st, "chorus"))

    def test_handover_keeps_two_histories_until_the_next_beat(self):
        ctl = self.auto_controller()
        ctl.settings.update(vis_auto=False)
        pipe = Pipeline.__new__(Pipeline)
        pipe.state, pipe._bank, pipe.clear = self.st, 0, True
        pipe._look = pipe._outgoing = pipe._motion_id = pipe._epoch = None

        def display(t):
            look, fade, epoch = ctl.look_state(t)
            result = pipe._handover(look, epoch, fade)
            pipe.clear = False
            return result

        self.push(10, bpm=100)
        self.assertEqual(display(10), 1)
        ctl.pick_look("liquid")
        self.assertEqual(display(11), 0)
        self.assertEqual(pipe._bank, 1)
        self.assertAlmostEqual(display(11.3), .5)
        self.assertEqual(pipe._outgoing, LOOK_KEYS.index("stage"))
        self.assertEqual(display(11.61), 1)
        self.assertIsNone(pipe._outgoing)
        ctl.pick_look("arena")
        self.assertEqual(display(12), 0)
        self.assertEqual(pipe._bank, 0)
        self.push(12.1, seed=7)
        self.assertEqual(display(12.1), 1)
        self.assertIsNone(pipe._outgoing)

    def test_auto_breaks_out_of_a_fade_on_the_hit(self):
        ctl = self.auto_controller()
        self.push(10, "breakdown")
        self.assertEqual(ctl.look_state(10)[1], 0)
        self.push(10.05, "drop", drop=True, downbeat=True)
        look, light, epoch = ctl.look_state(10.05)
        self.assertEqual(LOOK_KEYS[look], auto_look(self.st, "drop"))
        self.assertEqual(light, 1)
        self.assertEqual(ctl.look_state(10.06), (look, light, epoch))
        self.push(11, "chorus")
        self.assertEqual(ctl.look_state(11), (look, light, epoch))
        self.st.calm = True
        ctl.look_state(12)
        self.assertIn(ctl.settings["vis_look"], CALM_LOOKS)

    def test_auto_keeps_a_cast_per_song(self):
        for genre in ("rock", "pop", "edm", "hiphop"):
            for seed in range(12):
                self.st.genre, self.st.seed = genre, seed
                looks = [auto_look(self.st, k) for k in ("verse", "chorus", "drop", "verse")]
                self.assertEqual(len(set(looks)), 3)
                self.assertEqual(looks[0], looks[-1])
                self.assertTrue(set(looks).issubset(LOOK_KEYS))

    def test_wall_drops_do_not_wait_for_a_transition(self):
        wall = WallShow()
        self.push(20, "build")
        wall.run(self.st, 20)
        self.push(21, "drop", drop=True)
        wall.run(self.st, 21)
        self.assertEqual(wall._role, "drop")
        self.assertGreater(wall.intensity, 0.65)
        self.assertEqual(wall.state(21)[2], 1.0)
