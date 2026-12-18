"""Check musical timing before the Direct3D passes, without a display or player."""
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np
from PySide6.QtCore import QSize

from wled_audio.analysis import Features
from wled_audio.bridge import Backend, EXTRA_DEFAULTS
from wled_audio.vis_controller import VisController, auto_look
from wled_audio.visualizer import (CALM_LOOKS, LENSES, LOOK_KEYS, LOOK_SHORTCUTS, UBUF_SIZE, Pipeline,
                                   VisState, VisWindow, WallShow, _light_sizes)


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

    def test_camera_responds_to_tempo_and_to_fills_at_constant_volume(self):
        def speed(bpm, locked=True, spacing=30):
            self.st = VisState()
            for i in range(120):
                self.push(1. + i / 60, bpm=bpm, beat_lock=locked, kick=i % spacing == 0,
                          volume=.58, bass=.6, intensity=.65)
            return self.uniforms(self.st.fed)[289]

        self.assertGreater(speed(164), 2 * speed(84))
        self.assertAlmostEqual(speed(164, False), speed(84, False))
        self.assertGreater(speed(120, spacing=7), 1.5 * speed(120))
        self.assertGreater(speed(120, False, 7), 1.5 * speed(120, False))

    def test_camera_brakes_reverses_and_pushes_through_the_drop(self):
        shots = []
        for i in range(295):
            role = "chorus" if i < 100 else "breakdown" if i < 220 else "drop"
            self.push(1. + i / 60, role, kick=i % 12 == 0 and role != "breakdown",
                      bpm=144., volume=.56, bass=.6, intensity=.64, drop=i == 220)
            shots.append(self.uniforms(self.st.fed)[288:292])
        distance, speed, _, _ = np.array(shots).T
        self.assertGreater(speed[99], 1.)
        self.assertLess(speed[206], -.5)
        self.assertLess(distance[219], distance[100])
        self.assertGreater(speed[270], 1.)
        self.assertGreater(distance[-1], distance[219])
        self.assertLess(np.abs(np.diff(distance)).max(), .05)

    def test_midtempo_verse_has_one_pullback_per_four_bars(self):
        # Advance the actual grid. Holding beat_phase fixed hides extra turns.
        speeds = []
        previous = -1
        for i in range(538):
            pos = i / 33.6  # one beat every 560 ms
            beat = int(pos)
            hit = previous != beat
            self.push(1. + i / 60, bpm=60 / .56, beat_count=beat, beat_phase=pos - beat,
                      beat=hit, bar_beat=beat % 4, downbeat=hit and beat % 4 == 0,
                      kick=hit, volume=.6, intensity=.55, bass=.52)
            speeds.append(self.st.camera.speed)
            previous = beat
        self.assertGreater(min(speeds[60:403]), .4)
        self.assertLess(min(speeds[403:]), -.2)
        self.assertGreater(self.st.camera.distance, 3.)

    def test_soft_lights_and_low_playback_volume_leave_the_groove_moving(self):
        def replay(db):
            self.st = VisState()
            show = dict(role="verse", genre="rock", audio_driven=True, calm=True, song_calm=False)
            for i in range(150):
                f = Features(silent=False, level_db=db, volume=.64, bass=.6, intensity=.55,
                             bpm=107., beat_lock=True, kick=i % 34 == 0, hihat=i % 9 == 0)
                self.st.push(1. + i / 60, self.frame, None, f, 0., show)
            return self.uniforms(self.st.fed)

        soft, loud = replay(-42.), replay(-18.)
        self.assertLess(soft[91], .15)  # light level
        self.assertEqual(soft[151], 0.)  # strobes disabled
        self.assertGreater(soft[288], 1.)
        self.assertGreater(soft[288], .6 * loud[288])
        self.assertGreater(soft[187], .6 * loud[187])

    def test_sustained_bass_eases_travel_but_keeps_the_same_drum_clock(self):
        # Two equally loud grooves with identical hit flags and tempo.
        # The second has a distinct bass attack on each count.
        soft, punchy = VisState(), VisState()
        for i in range(420):
            pos = i / 35.
            kick = i % 35 == 0
            for st, bass in ((soft, .70), (punchy, .94 if i % 35 < 11 else .59)):
                f = Features(silent=False, level_db=-16., volume=.88, bass=bass, mid=.61,
                             bpm=3600 / 35, beat_lock=True, beat_count=int(pos), beat_phase=pos % 1,
                             kick=kick, kick_strength=.8, snare=i % 17 == 0, hihat=i % 8 == 0)
                st.push(1. + i / 60, self.frame, None, f, 0., dict(audio_driven=True, role="chorus"))
        self.assertLess(soft.camera.distance, .75 * punchy.camera.distance)
        self.assertLess(soft.drift[3], .75 * punchy.drift[3])
        self.assertGreater(punchy.camera.pace, .95)
        self.assertEqual(soft.beat_at(soft.fed), punchy.beat_at(punchy.fed))
        self.assertEqual(soft.kick_ts, punchy.kick_ts)
        self.assertEqual(soft.snare_ts, punchy.snare_ts)
        self.assertEqual(soft.activity, punchy.activity)

    def test_screen_plus_music_shares_pacing_without_changing_screen_exposure(self):
        # Playing the song at a different gain should not change its pace.
        def replay(db):
            self.st = VisState()
            for i in range(360):
                f = Features(silent=False, level_db=db, volume=.88, bass=.74, bpm=103.,
                             beat_lock=True, kick=i % 18 == 0, snare=i % 30 == 0)
                self.st.push(1. + i / 60, self.frame, None, f, 0., dict(music_motion=True))
            u = self.uniforms(self.st.fed)
            self.assertEqual(u[91], 1.)
            self.assertLess(u[134], .6)
            self.st.push(self.st.fed + 1 / 60, self.frame, None, f, 0., dict(music_motion=False))
            self.assertEqual(self.uniforms(self.st.fed)[134], 1.)
            return u[134]

        self.assertEqual(replay(-16.), replay(-40.))

    def test_build_releases_gentle_pacing_then_eases_back_into_the_groove(self):
        # A build can start over the same held bass note, before the next drum.
        pace = []
        for i in range(540):
            f = Features(silent=False, level_db=-18., volume=.73, bass=.69, bpm=97., beat_lock=True)
            show = dict(audio_driven=True, build=float(300 <= i < 330))
            self.st.push(1. + i / 60, self.frame, None, f, 0., show)
            pace.append(self.st.camera.pace)
        self.assertLess(pace[299], .55)
        self.assertGreater(pace[329], .9)   # opens in half a second
        self.assertGreater(pace[359], .7)   # softer landing
        self.assertLess(pace[-1], .55)

    def test_fast_six_count_map_pairs_camera_steps_without_retiming_beats(self):
        for meter in (4, 6):
            self.st = VisState()
            for i in range(180):
                pos = i / 17.4
                f = Features(silent=False, mapped_grid=True, level_db=-18., volume=.74,
                             bass=.65, bpm=3600 / 17.4, beat_lock=True,
                             beat_count=int(pos), beat_phase=pos % 1)
                self.st.push(1. + i / 60, self.frame, None, f, 0., dict(audio_driven=True, meter=meter))
            self.assertAlmostEqual(self.st.beat_at(self.st.fed), pos)
            self.assertAlmostEqual(self.st.bpm, f.bpm)
            self.assertAlmostEqual(self.st.camera._tempo, 190. if meter == 4 else f.bpm / 2., delta=1.)

    def test_new_notes_move_the_camera_without_drums_or_a_grid(self):
        def travel(changing):
            self.st = VisState()
            for i in range(180):
                chord = np.zeros(24, np.float32)
                chord[7 + ((i // 10) % 6 if changing else 0)] = .95
                f = Features(silent=False, beat_lock=False, level_db=-41., volume=.6,
                             bands=chord, bands_fast=chord)
                self.st.push(1. + i / 60, self.frame, None, f, 0., dict(audio_driven=True))
            return self.st.camera.distance

        self.assertGreater(travel(True), 1.8 * travel(False))

    def test_show_speed_changes_camera_and_drift_without_moving_the_beat(self):
        states = [VisState(), VisState()]
        for i in range(140):
            f = Features(silent=False, beat_lock=True, beat_count=i // 30,
                         beat_phase=(i % 30) / 30, volume=.5, intensity=.55)
            for st, speed in zip(states, (.7, 1.4)):
                st.push(1. + i / 60, self.frame, None, f, 0., dict(speed=speed))
        slow, fast = states
        self.assertAlmostEqual(slow.beat_at(slow.fed), fast.beat_at(fast.fed))
        self.assertAlmostEqual(2 * slow.camera.distance, fast.camera.distance)
        np.testing.assert_allclose(2 * slow.drift, fast.drift)
        before = slow.camera.distance
        slow.push(slow.fed + 1 / 60, self.frame, None, f, 0., dict(speed=2.))
        self.assertLess(abs(slow.camera.distance - before), .02)

    def test_camera_follows_the_drums_before_section_recognition_catches_up(self):
        # A long intro can still be labelled "intro" when the groove begins.
        for i in range(210):
            self.push(1. + i / 60, "intro", bpm=135., volume=.6, bass=.65, intensity=.68,
                      kick=i > 60 and i % 12 == 0, hihat=i > 60 and i % 6 == 0)
            if i == 59:
                self.assertLess(self.uniforms(self.st.fed)[289], -.2)
        self.assertGreater(self.uniforms(self.st.fed)[289], .75)

    def test_camera_can_pull_back_without_a_song_map_or_a_beat_lock(self):
        for i in range(410):
            busy = i < 300
            self.push(1. + i / 60, beat_lock=False, kick=busy and i % 12 == 0,
                      hihat=busy and i % 6 == 0, volume=.62 if busy else .28,
                      bass=.68 if busy else .07, intensity=.7 if busy else .29)
            if i == 299:
                self.assertGreater(self.uniforms(self.st.fed)[289], .8)
        self.assertLess(self.uniforms(self.st.fed)[289], -.2)

    def test_camera_freezes_on_silence_and_resets_on_seek(self):
        for i in range(90):
            self.push(1. + i / 60, "drop", volume=.77, bass=.55, kick=i % 15 == 0)
        now = self.st.fed
        point = self.uniforms(now)[288:292]
        backing = self.uniforms(now)[328:333]
        stage = self.uniforms(now)[336:340]
        self.assertGreater(point[0], .6)
        ahead = self.uniforms(now + .01)[288:292]
        self.assertAlmostEqual(ahead[0], point[0] + .01 * point[1], places=5)
        np.testing.assert_array_equal(self.uniforms(now)[288:292], point)
        for t in (now + .1, now + .3):
            self.st.push(t, self.frame, None, Features(silent=True), 0., dict(seed=5))
            np.testing.assert_array_equal(self.uniforms(t)[288:292], [point[0], 0, 0, point[3]])
            np.testing.assert_array_equal(self.uniforms(t)[328:333], backing)
            np.testing.assert_array_equal(self.uniforms(t)[333:336], 0.)
            np.testing.assert_array_equal(self.uniforms(t)[336:340], [stage[0], 0, 0, stage[3]])
        self.push(now + .32, beat_count=90)
        self.assertLess(abs(self.uniforms(now + .32)[288]), .01)
        self.assertLess(np.abs(self.uniforms(now + .32)[328:333]).max(), .01)
        # A new frame has a speed of its own, but no inherited travel.
        self.assertLess(np.abs(self.uniforms(now + .32)[[336, 339]]).max(), .01)

    def test_short_break_pauses_stage_motion_without_skipping_on_return(self):
        samples = []
        for i in range(300):
            pause = 240 <= i < 261
            self.push(1. + i / 60, bass=.06 if pause else .6, mid=.53, treble=.4,
                      level_db=-22. if pause else -13., volume=.65, beat_lock=True)
            samples.append(self.uniforms(self.st.fed))
        u = np.array(samples)
        np.testing.assert_array_equal(u[252:261, 338], 1.)
        np.testing.assert_array_equal(u[252:261, 337], 0.)
        self.assertGreater(u[252, 333], 0.)
        self.assertGreater(u[-1, 337], 0.)
        self.assertEqual(u[252, 339], u[260, 339])
        self.assertGreater(u[-1, 339], u[260, 339])
        np.testing.assert_allclose(np.diff(u[:, 336]), (u[1:, 337] + u[:-1, 337]) / 120, atol=1e-6)
        predicted = self.uniforms(self.st.fed + .01)
        self.assertAlmostEqual(predicted[336], u[-1, 336] + .01 * u[-1, 337], places=5)
        np.testing.assert_array_equal(self.uniforms(self.st.fed), u[-1])

    def test_backing_slows_through_a_vocal_break_without_rewinding(self):
        samples = []
        for i in range(390):
            full = i < 240 or i >= 360
            self.push(1. + i / 60, bass=.61 if full else .04, treble=.53,
                      volume=.62, mid=.61, lead_note=67., lead_conf=.9,
                      beat_lock=False, kick=i % 30 == 0, drop=i == 360)
            samples.append(self.uniforms(self.st.fed))
        u = np.array(samples)
        # The vocal, hats, level and kick flags continue across the break.
        self.assertGreater(u[345, 293], .85)
        self.assertLess(u[345, 334], .1)
        self.assertGreater(u[360, 335], .95)
        self.assertGreater(u[-1, 334], .9)
        self.assertLess(u[350, 329] - u[320, 329], .2 * (u[230, 329] - u[200, 329]))
        self.assertGreaterEqual(np.diff(u[:, 329]).min(), 0.)
        # Changing the speed must never scale the accumulated distance.
        np.testing.assert_allclose(np.diff(u[:, 332]), (u[1:, 333] + u[:-1, 333]) / 120, atol=1e-6)
        ahead = self.uniforms(self.st.fed + .01)
        self.assertAlmostEqual(ahead[332], u[-1, 332] + .01 * u[-1, 333], places=5)
        np.testing.assert_array_equal(self.uniforms(self.st.fed), u[-1])

    def test_camera_respects_calm_and_non_music(self):
        for i in range(110):
            f = Features(silent=False, bpm=165., beat_lock=True, volume=.9, bass=.9, intensity=.95)
            self.st.push(1. + i / 60, self.frame, None, f, 0, dict(role="drop", calm=True))
        self.assertLess(self.uniforms(self.st.fed)[289], .5)
        self.assertLess(self.uniforms(self.st.fed)[290], .2)
        self.st.push(3., self.frame, None, f, 0, dict(music=False))
        np.testing.assert_array_equal(self.uniforms(3.)[288:292], 0)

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
        np.testing.assert_array_equal(self.uniforms(1.13)[156:160], 0)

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
        self.assertLess(self.uniforms(1.5)[156:160].max(), .03)

    def test_calm_reduces_the_new_motion_and_non_music_disables_it(self):
        f = Features(silent=False, kick=True, kick_strength=1., snare=True)
        self.st.push(1., self.frame, None, f, 0, dict(calm=True))
        self.assertLessEqual(self.uniforms(1.)[156:160].max(), .31)
        self.st.push(1.02, self.frame, None, f, 0, dict(music=False))
        np.testing.assert_array_equal(self.uniforms(1.02)[156:160], 0.)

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
        np.testing.assert_array_equal(u[156:160], 0.)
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

    def test_spectrum_follows_the_strip_ring_and_clears_after_a_seek(self):
        st = self.st
        bands = np.eye(24, dtype=np.float32)
        for i in range(st.H + 1):
            b = bands[i % 24]
            self.frame.fill(1 + i % 200)
            self.push(1 + i / st.RATE, bands=b, bands_fast=b)
        # The newest row replaced the first one. The preceding row is
        # still the last in the array, in both history textures.
        for i in (st.H - 1, st.H):
            row = i % st.H
            np.testing.assert_array_equal(st.spectral[row], bands[i % 24] * 255)
            self.assertEqual(st.hist[row, 0, 0], 1 + i % 200)
        self.push(6., beat_count=90, bands=bands[4], bands_fast=bands[4])
        self.assertEqual(np.count_nonzero(st.spectral), 1)
        self.assertEqual(st.spectral[(st.rows - 1) % st.H, 4], 255)
        silent = Features(silent=True, beat_count=90, bands=bands[4], bands_fast=bands[4])
        st.push(6.02, self.frame, None, silent, 0., dict(role="verse", seed=5))
        np.testing.assert_array_equal(st.spectral[(st.rows - 1) % st.H], 0)

    def test_frequency_crests_fall_independently_between_notes(self):
        bands = np.eye(24, dtype=np.float32)
        self.push(1., bands=bands[4], bands_fast=bands[4])
        first = self.uniforms(1.)[188:284].reshape(24, 4)
        np.testing.assert_array_equal(first[4, :3], 1.)
        np.testing.assert_array_equal(first[5:], 0.)
        self.push(1.1, bands=bands[18], bands_fast=bands[18])
        notes = self.uniforms(1.1)[188:284].reshape(24, 4)
        self.assertGreater(notes[4, 1], notes[4, 0] + .4)
        self.assertLess(notes[4, 2], .5)
        np.testing.assert_array_equal(notes[18, :3], 1.)
        self.assertTrue(np.all(notes[:, 1] >= notes[:, 0]))
        # A display refresh cannot step the falling crest a second time.
        np.testing.assert_array_equal(notes.ravel(), self.uniforms(1.1)[188:284])
        self.push(1.2, beat_count=90)
        np.testing.assert_array_equal(self.uniforms(1.2)[188:288], 0.)

    def test_steady_chord_leaves_headroom_for_the_next_note(self):
        chord = np.zeros(24, np.float32)
        chord[10] = .8
        for i in range(120):
            self.push(1. + i / 60, bands=chord, bands_fast=chord)
        live, crest, attack, bed = self.uniforms(3.)[188:284].reshape(24, 4)[10]
        self.assertLess(attack, .001)
        self.assertLess(live, .5)
        self.assertLess(crest, .5)
        self.assertGreater(bed, .75)
        chord[10] = 1.
        self.push(3., bands=chord, bands_fast=chord)
        new = self.uniforms(3.)[188:284].reshape(24, 4)[10]
        self.assertGreater(new[2], .35)
        self.assertGreater(new[0], live + .25)
        np.testing.assert_array_equal(self.uniforms(3.6)[188:288], 0.)

    def test_non_music_and_calm_modes_cap_band_motion(self):
        f = Features(silent=False, bands_fast=np.ones(24, np.float32))
        self.st.push(1., self.frame, None, f, 0., dict(calm=True))
        self.assertAlmostEqual(self.uniforms(1.)[188:288].max(), .3)
        self.st.push(1.02, self.frame, None, f, 0., dict(music=False))
        np.testing.assert_array_equal(self.uniforms(1.02)[188:], 0.)

    def test_large_layers_follow_the_light_without_teleporting_on_a_kick(self):
        self.push(.9)
        self.push(1., kick=True, kick_strength=1.)
        # A long tick still converges without overshooting.
        self.assertTrue(0. < self.uniforms(1.)[284] < 1.)
        self.push(1.1, seed=7)
        self.push(1.1 + 1 / 60, seed=7, kick=True, kick_strength=1.)
        hit = self.uniforms(1.1 + 1 / 60)
        self.assertEqual(hit[156], 1.)
        self.assertTrue(.0 < hit[284] < .25)
        between = self.uniforms(1.1 + 1.5 / 60)
        self.assertGreater(between[284], hit[284])
        np.testing.assert_array_equal(hit, self.uniforms(1.1 + 1 / 60))
        for i in range(2, 6):
            self.push(1.1 + i / 60, seed=7)
        follow = self.uniforms(1.1 + 5 / 60)
        self.assertGreater(follow[284], hit[284])
        self.assertLess(follow[156], hit[156])
        self.push(1.2, seed=8)
        np.testing.assert_array_equal(self.uniforms(1.2)[284:288], 0.)

    def test_band_motion_advances_with_sound_independently_of_display_refresh(self):
        for i in range(60):
            self.push(1 + i / 60, bass=1., mid=.4, treble=.1, volume=.5)
        phases = self.uniforms(2.)[184:188]
        self.assertGreater(phases[0], phases[1])
        self.assertGreater(phases[1], phases[2])
        self.assertGreater(phases[2], 0.)
        np.testing.assert_array_equal(self.uniforms(2.)[184:188], phases)
        # The display can interpolate up to one tick but cannot advance
        # the simulation while audio input is stalled.
        np.testing.assert_allclose(self.uniforms(3.)[184:188], phases)
        self.push(3., seed=27)
        self.assertLess(self.uniforms(3.)[184:188].max(), .02)

    def test_chord_and_timbre_follow_the_audio_source(self):
        chord = np.zeros(12, np.float32)
        chord[[0, 4, 7]] = [1., .6, .85]
        self.push(1., chroma=chord, centroid=.72)
        u = self.uniforms(1.)
        np.testing.assert_array_equal(u[160:172], chord)
        self.assertAlmostEqual(u[172], .72)
        np.testing.assert_array_equal(self.uniforms(1.6)[160:172], 0.)
        self.st.push(1.7, self.frame, None, Features(silent=False, chroma=chord), 0, dict(music=False))
        np.testing.assert_array_equal(self.uniforms(1.7)[160:172], 0.)

    def test_predicted_positions_survive_a_fill_and_match_the_real_burst(self):
        self.push(10., mapped_grid=True, snare_in=.3, kick_in=.3)
        u = self.uniforms(10.)
        np.testing.assert_array_equal(u[173:175], 0.)
        self.push(10.1, mapped_grid=True, snare_in=.2, kick_in=.2, snare=True)
        midway = self.uniforms(10.15)
        np.testing.assert_allclose(midway[173:175], .5)
        np.testing.assert_array_equal(u[176:178], midway[176:178])
        self.assertNotEqual(midway[76], u[176])
        self.push(10.3, mapped_grid=True, snare=True, kick=True, snare_in=.8, kick_in=.5)
        hit = self.uniforms(10.3)
        np.testing.assert_array_equal(hit[[76, 68]], u[176:178])
        np.testing.assert_array_equal(hit[173:175], -1.)
        np.testing.assert_array_equal(hit, self.uniforms(10.3))

    def test_kick_waves_keep_their_own_bass_peak_and_reset_on_seek(self):
        # Two equally confident detections, only the first has a strong low end.
        self.push(1., kick=True, kick_strength=1., bass=.19)
        np.testing.assert_allclose(self.uniforms(1.)[324:328], [.19, 0., 0., 0.])
        self.push(1.04, bass=.83)
        self.push(1.08, bass=.98)
        self.push(1.2, kick=True, kick_strength=1., bass=.21)
        self.push(1.24, bass=.14)
        u = self.uniforms(1.24)
        np.testing.assert_allclose(u[64:66], [.04, .24])
        np.testing.assert_allclose(u[324:328], [.21, .83, 0., 0.])
        np.testing.assert_array_equal(self.uniforms(1.9)[324:328], 0.)
        self.push(2., beat_count=12, bass=.8)
        np.testing.assert_array_equal(self.uniforms(2.)[324:328], 0.)

    def test_anticipated_kick_samples_the_input_when_the_audio_arrives(self):
        self.push(1., kick=True, kick_lead=.18, bass=.97)
        self.push(1.13, kick=True, kick_lead=.18, bass=.16)
        self.push(1.2, bass=.78)
        u = self.uniforms(1.2)
        np.testing.assert_allclose(u[64:66], [.07, .2])
        np.testing.assert_allclose(u[324:326], [0., .78])
        self.push(1.33, bass=.25)
        np.testing.assert_allclose(self.uniforms(1.33)[324:326], [.25, .78])

    def test_forecast_never_fires_a_drum_and_lost_sync_cancels_the_launch(self):
        self.push(2., mapped_grid=True, snare_in=.27, kick_in=.27)
        self.assertGreater(self.uniforms(2.1)[173], 0.)
        self.push(2.12, snare_in=.15, kick_in=.15)
        np.testing.assert_array_equal(self.uniforms(2.12)[173:175], -1.)
        self.push(2.2, mapped_grid=True, snare_in=.3, kick_in=.3)
        self.push(2.24, mapped_grid=True, beat_count=12)
        np.testing.assert_array_equal(self.uniforms(2.24)[173:175], -1.)
        self.push(2.3, mapped_grid=True, snare_in=.2, kick_in=.2, beat_count=12)
        np.testing.assert_array_equal(self.uniforms(2.55)[[8, 60]], 99.)
        np.testing.assert_array_equal(self.uniforms(2.55)[173:175], -1.)

    def test_section_variation_glides_and_a_new_song_starts_fresh(self):
        self.push(1.)
        first = self.uniforms(1.)[175]
        self.push(1.016, "chorus")
        u = self.uniforms(1.016)
        self.assertTrue(0 < abs(u[175] - first) < .04)
        self.assertGreater(u[179], 0.)
        for i in range(1, 41):
            self.push(1.016 + i / 60, "chorus")
        self.assertGreater(abs(self.uniforms(1.7)[175] - first), .2)
        self.st._bars = 16
        self.push(1.8, seed=7)
        self.push(1.9, seed=5)
        self.assertEqual(self.uniforms(1.9)[175], first)
        self.assertEqual(self.uniforms(1.9)[179], 0.)

    def test_lens_crossfades_without_moving_the_scope(self):
        self.assertEqual(set(LOOK_KEYS), set(LENSES))
        np.testing.assert_array_equal(LENSES["scope"][:3], 0.)
        old, new = LOOK_KEYS.index("scope"), LOOK_KEYS.index("arena")
        for mix in (0., .5, 1.):
            data = self.st.uniforms(1., 1 / 60, (1280, 720), (1280, 720), new,
                                    False, 1., 1., False, fade=mix, outgoing=old)
            lens = np.frombuffer(data, np.float32)[180:184]
            np.testing.assert_allclose(lens, np.average([LENSES["scope"], LENSES["arena"]],
                                                        weights=[1. - mix, mix], axis=0))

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
        backend = SimpleNamespace(settings=settings, put=settings.__setitem__, save=Mock())
        with (patch("wled_audio.vis_controller.VisWindow"), patch("wled_audio.vis_controller.QGuiApplication"),
              patch.object(VisController, "_fill_displays")):
            ctl = VisController(backend)
        ctl.state = self.st
        return ctl

    def test_game_background_choices_and_shortcuts_leave_regular_look_intact(self):
        ctl = self.auto_controller()
        self.st.game = g = SimpleNamespace(on=True, mode="pads")
        def shown(t):
            return LOOK_KEYS[ctl.look_state(t)[0]]
        self.assertEqual(shown(1), "wall")
        g.mode = "bass"
        self.assertEqual(shown(2), "bass")
        ctl.step_look(1)
        self.assertEqual(shown(3), LOOK_KEYS[0])
        ctl.backend.save.assert_called_once()
        for i, key in enumerate(LOOK_KEYS):
            ctl.pick_look(key)
            self.assertEqual(shown(4+i), key)
            self.assertEqual(ctl.settings["game_look"], key)
        ctl.pick_game_look("unavailable")
        self.assertEqual(shown(22), LOOK_KEYS[-1])
        ctl.set_wall("rings")
        self.assertEqual(shown(23), "wall")
        self.assertTrue(ctl.settings["vis_auto"])
        self.assertEqual(ctl.settings["vis_look"], "stage")
        g.on = False
        self.assertEqual(shown(24), "stage")
        g.on = True
        self.assertEqual(shown(25), "wall")

    def test_follow_visualizer_supports_auto_and_mode_default(self):
        ctl = self.auto_controller()
        self.st.game = SimpleNamespace(on=True, mode="band")
        ctl.set_auto(False)
        ctl.pick_game_look("follow")
        self.assertEqual(LOOK_KEYS[ctl.look_state(1)[0]], "stage")
        ctl.pick_game_look("mode")
        self.assertEqual(LOOK_KEYS[ctl.look_state(2)[0]], "bass")
        self.push(10, "chorus")
        ctl.set_auto(True)
        self.assertEqual(ctl.settings["game_look"], "follow")
        self.assertEqual(LOOK_KEYS[ctl.look_state(10)[0]], auto_look(self.st, "chorus"))

    def test_game_overlay_keeps_live_motion_spectrum_and_lead_for_all_looks(self):
        for i in range(60):
            self.push(10+i/60, bpm=120, beat_count=i//30, bass=.65, mid=.51, treble=.4,
                      lead_note=64, lead_conf=.9, volume=.6, level_db=-18.,
                      bands=np.full(24, .65), bands_fast=np.full(24, .65))
        for i, key in enumerate(LOOK_KEYS):
            args = (self.st.fed, 1/60, (1280,720), (1280,720), i, False, 1., 1., False)
            normal = np.frombuffer(self.st.uniforms(*args), np.float32)
            game = np.frombuffer(self.st.uniforms(*args, game=1.), np.float32)
            self.assertEqual(game[139], 1.)
            np.testing.assert_array_equal(game[156:340], normal[156:340], err_msg=key)
            self.assertTrue(game[188:284].any(), key)
            self.assertTrue(game[288:292].any(), key)

    def test_hdr10plus_requires_hdr_and_uses_a_separate_shader_mode(self):
        ctl = self.auto_controller()
        self.assertTrue(ctl.gaming_wanted())
        ctl.settings["vis_hdr"] = False
        self.assertFalse(ctl.gaming_wanted())
        ctl.settings.update(vis_hdr=True, vis_hdr10plus=False)
        self.assertFalse(ctl.gaming_wanted())
        for hdr, gaming, expected in [(False, True, 0), (True, False, 1), (True, True, 2)]:
            data = self.st.uniforms(10, 1 / 60, (1920, 1080), (1280, 720), 0,
                                    hdr, 4.5, 940 / 360, False, gaming=gaming)
            self.assertEqual(np.frombuffer(data, np.float32)[21], expected)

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

    def test_effects_match_physical_pixels_through_uhd(self):
        self.assertTrue(EXTRA_DEFAULTS["vis_full_detail"])
        for w, h in ((835, 471), (1920, 1080), (2560, 1440), (5120, 1440), (2160, 3840), (3840, 2160)):
            size = QSize(w, h)
            self.assertEqual(next(_light_sizes(size, True)), size)
        self.assertEqual(list(_light_sizes(QSize(7680, 4320), True)),
                         [QSize(3840, 2160), QSize(1920, 1080), QSize(1280, 720)])
        self.assertEqual(list(_light_sizes(QSize(2160, 3840), False)), [QSize(720, 1280)])
        self.assertEqual(list(_light_sizes(QSize(640, 360), True)), [QSize(640, 360)])

    def test_effects_fallback_and_live_switch_keep_the_scene_native(self):
        pipe = Pipeline.__new__(Pipeline)
        pipe.size = pipe.light_size = QSize()
        pipe._full_detail = True
        pipe.scene = Mock()
        pipe.light = [Mock() for _ in range(4)]
        pipe.bloom = [Mock() for _ in range(5)]
        pipe.rt, pipe.srbs = [Mock()], [Mock()]
        size = QSize(3840, 2160)
        # A partial allocation must never mix resolutions in a dissolve.
        pipe.light[2].create.side_effect = [False, True, True, True]
        pipe.ensure(size)
        for t in pipe.light:
            t.destroy.assert_called_once()
            self.assertEqual(t.setPixelSize.call_args.args[0], QSize(1920, 1080))
        self.assertEqual(pipe.light_size, QSize(1920, 1080))
        pipe.clear = False
        pipe.ensure(size)
        self.assertFalse(pipe.clear)
        self.assertEqual(pipe.light[2].create.call_count, 2)
        pipe.scene.pixelSize.return_value = size
        pipe.ensure(size, False)
        self.assertTrue(pipe.clear)
        self.assertEqual(pipe.light_size, QSize(1280, 720))
        pipe.ensure(size, True)
        self.assertEqual(pipe.light_size, size)
        pipe.scene.setPixelSize.assert_called_once_with(size)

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
        # Start outside the pool of opening looks, ensuring a real fade
        # regardless of which one this song is assigned.
        ctl.settings["vis_look"] = ctl._shown = "arena"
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
        for genre in ("rock", "pop", "edm", "hiphop", "jazz", "acoustic", "classical", "chill", "metal", "latin"):
            for seed in range(60):
                self.st.genre, self.st.seed = genre, seed
                looks = [auto_look(self.st, k) for k in ("verse", "chorus", "drop", "verse")]
                self.assertEqual(len(set(looks)), 3)
                self.assertEqual(looks[0], looks[-1])
                self.assertTrue(set(looks).issubset(LOOK_KEYS))
                opening = auto_look(self.st, "intro")
                self.assertNotIn(opening, looks)
                self.assertEqual(opening, auto_look(self.st, "breakdown"))
                self.assertIn(opening, CALM_LOOKS)

    def test_abstract_looks_can_lead_a_drop_and_all_sections_stay_distinct(self):
        self.st.genre = "edm"
        drops = set()
        for seed in range(100):
            self.st.seed = seed
            cast = [auto_look(self.st, role) for role in ("intro", "verse", "chorus", "drop")]
            self.assertEqual(len(set(cast)), len(cast))
            drops.add(cast[-1])
        self.assertTrue({"afterimage", "nebula", "ferrofluid"} <= drops)

    def test_visualizer_shortcuts_reach_the_expected_look_and_leave_auto(self):
        ctl = self.auto_controller()
        win = SimpleNamespace(state=self.st, page=ctl, step_look=SimpleNamespace(emit=ctl.step_look))
        for key, name in LOOK_SHORTCUTS.items():
            ctl.set_auto(True)
            VisWindow.keyPressEvent(win, SimpleNamespace(key=lambda: int(key)))
            self.assertFalse(ctl.auto_wanted())
            self.assertEqual(ctl.settings["vis_look"], name)

    def test_wall_drops_do_not_wait_for_a_transition(self):
        wall = WallShow()
        self.push(20, "build")
        wall.run(self.st, 20)
        self.push(21, "drop", drop=True)
        wall.run(self.st, 21)
        self.assertEqual(wall._role, "drop")
        self.assertGreater(wall.intensity, 0.65)
        self.assertEqual(wall.state(21)[2], 1.0)
