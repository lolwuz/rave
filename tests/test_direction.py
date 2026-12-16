"""Beat-by-beat checks of the director without a display, audio device or WLED."""
import os
import unittest

import numpy as np

from wled_audio.analysis import Features
from wled_audio.director import Director
from wled_audio.effects import EFFECTS, build_progress
from wled_audio.genre import GenreResult
from wled_audio.palettes import PALETTES
from wled_audio.theme import ThemeStore


class DirectionTests(unittest.TestCase):
    def setUp(self):
        self.store = ThemeStore(os.devnull)
        self.d = Director(64, self.store)
        self.d.mode = "genre"
        self.d.lock_genre = "edm"
        self.d.new_song("test stage", "Test")
        self.d.has_top = self.d.has_back = True
        self.d.theme.roles.update(build=["Riser"], drop=["CO2 Jets"], chorus=["Moving Heads"])

    def tick(self, role, *, live=False, silent=False, dt=1 / 60, **kwargs):
        f = Features(silent=silent, song_age=20, learned=not live, role="" if live else role,
                     section=role if role in ("build", "breakdown", "drop") else "normal",
                     volume=0.7, bass=0.6, treble=0.4, beat_conf=1.0, **kwargs)
        self.d.update(f, dt, GenreResult(), silent_look=False)
        floor = self.d.render(f, dt, {})
        for layer in (floor, self.d.top_frame, self.d.back_frame):
            self.assertEqual(layer.shape, (64, 3))
            self.assertTrue(np.all((0 <= layer) & (layer <= 1)))
        return floor

    def test_build_winds_up_then_releases_on_drop(self):
        self.tick("breakdown")
        levels = []
        for i in range(240):
            t = i / 60
            image = self.tick("build", section_age=t, drop_in=4 - t, part_left=4 - t,
                              beat_phase=(2 * t) % 1, beat_count=int(2 * t))
            self.assertAlmostEqual(self.d.build, t / 4)
            levels.append(image.max(axis=1).mean())
        self.assertGreater(self.d.breath, 0.95)
        self.assertGreater(np.mean(levels[180:210]), 1.5 * np.mean(levels[:30]))
        self.assertLess(levels[-1], 0.55 * np.mean(levels[180:210]))
        peak = self.tick("drop", drop=True, downbeat=True, beat=True)
        self.assertEqual((self.d.build, self.d.breath), (0, 0))
        self.assertGreaterEqual(self.d.impact, 0.8)
        self.assertGreater(peak.max(axis=1).mean(), 2 * levels[-1])
        for i in range(50):
            self.tick("drop", section_age=(i + 1) / 60)
        self.assertEqual(self.d.impact, 0)
        self.tick("drop", section_age=8.0, downbeat=True, beat=True)
        self.assertEqual(self.d.role, "chorus")
        self.assertEqual(self.d.impact, 0)

    def test_learned_chorus_pickup_and_seek(self):
        self.tick("verse", next_role="chorus", part_left=4.0)
        self.assertEqual(self.d.build, 0)
        self.tick("verse", next_role="chorus", part_left=0.5)
        self.assertGreater(self.d.build, 0.2)
        self.assertEqual(self.d.breath, 0)
        self.tick("chorus", section_age=9.0)
        self.assertEqual((self.d.impact, self.d.hit), (0, 0))
        self.tick("verse")
        self.tick("chorus", section_age=0.01)
        self.assertGreater(self.d.impact, 0)
        self.d.new_song("another", "Another")
        self.assertEqual((self.d.impact, self.d.hit), (0, 0))

    def test_release_inside_a_peak_and_after_the_handoff(self):
        self.tick("drop", section_age=2.)
        self.assertEqual(self.d.impact, 0)
        self.tick("drop", drop=True, kick=True, section_age=4.)
        self.assertGreater(self.d.impact, .7)
        self.tick("drop", section_age=8., beat=True, downbeat=True)
        self.assertEqual(self.d.role, "chorus")
        self.tick("drop", drop=True, kick=True, section_age=9.)
        self.assertEqual(self.d.role, "drop")
        self.assertGreater(self.d.impact, .7)

    def test_transition_accent_and_first_chorus_snare(self):
        self.tick("breakdown")
        self.tick("verse", accent=True)
        self.assertGreater(self.d.hit, 0)
        self.d.layers = True
        self.d.theme.roles["chorus"] = ["Spectrum"]
        self.tick("chorus", part_n=1, part_of=3, snare=True)
        self.assertGreater(self.d._pop.max(), .1)

    def opening(self, *, learned=False, drums=True, volume=0.7, level_db=-17, locked=True):
        roles = []
        for i in range(9):
            f = Features(silent=False, section="normal", song_age=i / 2, volume=volume, level_db=level_db,
                         beat_lock=locked, beat=True, downbeat=i % 4 == 0, bar_beat=i % 4,
                         beat_count=i, kick=drums and i % 2 == 0, kick_strength=.85,
                         snare=drums and i % 2 == 1, learned=learned, role="intro" if learned else "")
            self.d.update(f, 1 / 60, GenreResult(), silent_look=False)
            roles.append(self.d.role)
        return roles

    def test_live_intro_yields_to_a_real_groove_on_the_one(self):
        self.assertEqual(self.opening(), ["intro"] * 8 + ["verse"])
        self.assertEqual(self.d.hit, 0)

    def test_intro_respects_the_map_quiet_music_and_lighting_controls(self):
        for opts in (dict(learned=True), dict(drums=False), dict(volume=.14), dict(level_db=-53), dict(locked=False)):
            with self.subTest(opts=opts):
                self.d.new_song("opening", "Opening")
                self.assertEqual(self.opening(**opts), ["intro"] * 9)
        self.d.new_song("held", "Held")
        self.d.set_hold(True)
        self.assertEqual(self.opening(), ["intro"] * 9)
        self.d.set_hold(False)
        self.d.lock_genre = "chill"
        self.d.new_song("soft", "Soft")
        self.assertEqual(self.opening(), ["intro"] * 9)

    def test_syncopated_attacks_move_locally_in_opposite_directions(self):
        self.d.smooth = 0
        self.d.strobe_ok = False
        self.d.cur_name = "Blocks"
        self.d.theme.roles["verse"] = ["Blocks"]
        distance = self.d.effect("Blocks").d
        for event, direction in ((dict(kick=True, kick_strength=.9), 1),
                                 (dict(onset=True, onset_strength=.9), -1)):
            img = self.tick("verse", beat_phase=.5, **event)
            start = distance[img.max(axis=1).argmax()]
            self.assertGreater(img.max(), .1)
            self.assertLess(np.count_nonzero(img.max(axis=1) > .08), 16)
            for _ in range(6):
                img = self.tick("verse", beat_phase=.7)
            end = distance[img.max(axis=1).argmax()]
            self.assertGreater((end - start) * direction, .2)
            self.assertEqual(self.d.hit, 0)

    def test_beat_cues_leave_space_for_the_snare_and_hat(self):
        self.d.theme.roles["verse"] = ["Lasers"]
        self.tick("verse", snare=True, hihat=True)
        self.assertGreater(self.d._pop.max(), .15)
        self.assertGreater(self.d._spark.max(), .15)

    def test_no_extra_pickups_over_manual_or_soft_cues(self):
        for flag in ("picked", "hold", "calm", "layers"):
            with self.subTest(flag=flag):
                self.d.new_song("beat", "Beat")
                self.d.theme.roles["verse"] = ["Blocks"]
                self.tick("verse")
                setattr(self.d, flag, flag != "layers")
                self.tick("verse", beat_phase=.5, snare=True, kick=True, kick_strength=.95)
                self.assertEqual(self.d._pop.max(), 0)
                self.assertEqual(self.d._pickup_age, 1)
                setattr(self.d, flag, flag == "layers")

    def test_live_build_catches_the_next_beat_no_blackout(self):
        self.tick("breakdown", live=True)
        self.tick("build", live=True, phrase_bar=6, section_age=0.2)
        self.assertEqual(self.d.role, "breakdown")
        self.tick("build", live=True, phrase_bar=6, section_age=0.3, beat=True)
        self.assertEqual(self.d.role, "build")
        self.tick("build", live=True, section_age=8.0)
        self.assertGreater(self.d.build, 0.75)
        self.assertLess(self.d.build, 1)
        self.assertEqual(self.d.breath, 0)
        self.tick("drop", live=True, drop=True, kick=True)
        self.assertGreater(self.d.impact, 0)

    def test_build_clock_uses_beats_and_current_part(self):
        a = Features(section="build", beat_conf=1, bpm=90, section_age=8)
        b = Features(section="build", beat_conf=1, bpm=180, section_age=4)
        self.assertAlmostEqual(build_progress(a), build_progress(b))
        a.learned, a.part_left, a.drop_in = True, 2, 60
        self.assertAlmostEqual(build_progress(a), 0.8)

    def test_calm_and_strobe_controls(self):
        self.assertIs(self.d.store, self.store)
        self.d.theme.roles["drop"] = ["Strobe", "Strobe Bars"]
        self.d.strobe_ok = False
        self.tick("build", section_age=3.0, drop_in=1.0)
        self.tick("drop", drop=True)
        self.assertFalse(EFFECTS[self.d.cur_name].strobe)
        self.assertFalse(EFFECTS[self.d.top_name].strobe)
        self.d.new_song("quiet", "Quiet")
        self.d.strobe_ok = True
        self.d.calm = True
        self.d.theme.roles["drop"] = ["Blinders", "Strobe"]
        self.tick("build", drop_in=0.01)
        self.assertLessEqual(self.d.breath, 0.25)
        self.tick("drop", drop=True, accent=True)
        self.assertEqual((self.d.hit, self.d.impact), (0, 0))
        self.assertNotIn(self.d.cur_name, ("Blinders", "Strobe"))

    def test_effect_lock_has_no_show_overlays(self):
        self.d.mode = "effect"
        self.d.lock_effect = "Spectrum"
        self.tick("build", section_age=3.99, drop_in=0.01)
        self.assertEqual((self.d.build, self.d.breath), (0, 0))
        self.tick("drop", drop=True, downbeat=True)
        self.assertEqual(self.d.cur_name, "Spectrum")
        self.assertEqual((self.d.impact, self.d.hit), (0, 0))

    def test_short_drop_does_not_dip_or_flash_again_at_chorus(self):
        self.tick("build", section_age=3.0, drop_in=0.1)
        self.tick("drop", drop=True)
        self.tick("drop", section_age=2.0, dt=2)
        self.tick("chorus", downbeat=True, beat=True)
        self.assertEqual(self.d.impact, 0)
        self.assertEqual(self.d.trans, "cut")

    def test_return_to_live_does_not_replay_an_old_drop(self):
        self.tick("verse")
        self.tick("drop", live=True, section_age=9.0)
        self.assertEqual(self.d.role, "verse")
        self.assertEqual(self.d.impact, 0)

    def test_returning_chorus_opens_then_recedes_before_a_verse(self):
        # A silent spectrum isolates the supporting wash from the primary cue.
        self.d.theme.roles["chorus"] = ["Spectrum", "Stage Wash"]
        self.d.layers = True
        self.d.smooth = 0
        self.d.cur_name = "Spectrum"
        self.d.pal_mix = 1
        frames = []
        for i in range(160):
            t = i / 10
            image = self.tick("chorus", part_n=3, part_of=3, section_age=t,
                              part_left=16 - t, part_len=16, next_role="verse", dt=0.1)
            frames.append(image.max(axis=1).mean())
        self.assertGreater(np.mean(frames[90:110]), 1.4 * np.mean(frames[15:35]))
        self.assertLess(frames[-1], 0.8 * frames[110])

    def test_aborted_build_and_soft_restart_do_not_flash(self):
        self.tick("build", live=True, section_age=3.0)
        self.tick("verse", live=True, part="chorus", beat=True)
        self.assertEqual(self.d.role, "chorus")
        self.assertEqual(self.d.trans, "fade")
        self.assertEqual((self.d.impact, self.d.build, self.d.hit), (0, 0, 0))
        for _ in range(10):
            self.tick("chorus", silent=True, dt=0.1)
        self.assertLess(self.d.top_level, 0.05)
        self.tick("chorus")
        self.assertEqual(self.d.hit, 0)

    def test_truss_consumes_delayed_edges_once_despite_tempo_change(self):
        samples = []
        for i in range(24):
            self.d._clock = i / 60
            f = Features(silent=False, bpm=60 if i < 6 else 180, beat=i == 2,
                         kick=i == 2, kick_strength=0.85 if i == 2 else 0, snare=i == 5)
            samples.append(self.d._truss_sample(f))
        self.assertEqual(sum(f.beat for f in samples), 1)
        self.assertEqual(sum(f.kick for f in samples), 1)
        self.assertEqual(sum(f.snare for f in samples), 1)
        self.assertAlmostEqual(max(f.kick_strength for f in samples), 0.85)
        self.assertFalse(any(f.kick for f in samples[:7]))

    def test_bar_motion_ignores_pickup_and_respects_triple_meter(self):
        self.tick("verse", downbeat=True, beat_count=7)
        self.tick("verse", downbeat=True, beat_count=10)
        self.assertEqual(self.d._meter, 3)
        for look in ("Moving Heads", "Spotlights", "Truss Chase"):
            with self.subTest(look=look):
                def render(offset):
                    e = EFFECTS[look](72)
                    for i in range(12):
                        f = Features(silent=False, volume=.6, beat_conf=1, beat_count=offset + i // 4,
                                     bar_beat=i // 4, beat_phase=(i % 4) / 4)
                        out = e.render(f, 0.05, PALETTES["neon"], dict(seed=3, bar=1, meter=3, shift=0, speed=1))
                    return out

                np.testing.assert_array_equal(render(1), render(10))

    def test_chase_repeats_on_return_and_varies_by_song(self):
        def pattern(seed, bar):
            e = EFFECTS["Lasers"](64)
            e.render(Features(), 1 / 60, PALETTES["neon"], dict(seed=seed, bar=bar))
            return e.pattern().random(8)

        np.testing.assert_array_equal(pattern(8, 0), pattern(8, 4))
        self.assertFalse(np.array_equal(pattern(8, 0), pattern(9, 0)))

    def test_strobe_bars_wait_for_real_ticks(self):
        effect = EFFECTS["Strobe Bars"](64)
        f = Features(silent=False, beat_count=4, beat_phase=0.1, beat_conf=1, intensity=0.5)
        effect.render(f, 0.02, PALETTES["neon"], {})
        parity = effect.parity
        f.intensity = 0.9
        effect.render(f, 0.02, PALETTES["neon"], {})
        self.assertEqual(effect.parity, parity)
        f.beat_phase = 0.5
        effect.render(f, 0.02, PALETTES["neon"], {})
        self.assertNotEqual(effect.parity, parity)
