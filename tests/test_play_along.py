"""Play Along's learned lead, its four playable notes and the live game paths."""
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np

from tests.test_recognition import analyze, song_data, SR
from wled_audio.analysis import NB
from wled_audio.game import Game, build_chart, HELD, MISSED, PERFECT
from wled_audio.game_sound import GameSound
from wled_audio.midi import Controller, PAD_NOTES, parse
from wled_audio.preview import PreviewSong


def song(events=(), pos0=0., n=800):
    s = SimpleNamespace(meta={"title": "Test", "key": "test"}, genre="rock", pos0=pos0, end=pos0+n/100,
                        tone=np.zeros(n, np.uint8), tclr=np.ones(n, np.uint8), flags=np.zeros(n, np.uint8),
                        bands=np.zeros((n, NB), np.uint8), sections=[], beats=np.array([]),
                        downbeats=np.array([]), drops=[2.])
    for a, b, note in events:
        s.tone[a:b], s.tclr[a:b] = note, 150
    return s


class LeadChartTests(unittest.TestCase):
    def test_recorded_audio_to_pads_no_grid_or_drum_filler(self):
        phrase = [(60, .21), (62, .24), (65, .6), (64, .34)]
        line = [(0, .27), *phrase, (0, .48), *phrase, (0, .2)]
        audio = []
        for pitch, length in line:
            t = np.arange(round(SR * length)) / SR
            hz = 440 * 2 ** ((pitch - 69) / 12) if pitch else 0
            audio.append(.25 * np.sin(2 * np.pi * hz * t))
        rec = analyze(np.concatenate(audio).astype(np.float32))
        data = song_data(rec)
        data["arrays"].update(tone=rec.tone[:rec.n], tclr=rec.tclr[:rec.n])
        s = PreviewSong(data, {})
        s.set_pos0(7.)
        c = build_chart(s, mode="along", part="drums")
        np.testing.assert_array_equal(c.pitch, [60, 62, 65, 64] * 2)
        np.testing.assert_allclose(c.t - 7., [.27, .48, .72, 1.32, 2.14, 2.35, 2.59, 3.19], atol=.04)
        np.testing.assert_array_equal(c.lane, [0, 1, 3, 2] * 2)
        np.testing.assert_allclose(c.dur[[2, 6]], .6, atol=.04)
        self.assertFalse(c.big.any())

    def test_riff_has_same_fingering_between_different_runs_and_after_key_change(self):
        notes = [59, 60, 64, 67, 62, 76, 80, 65, 69, 72, 67, 57]
        s = song([(30*i, 30*i + 20, p) for i, p in enumerate(notes)], pos0=3.12)
        c = build_chart(s, mode="along")
        np.testing.assert_array_equal(c.lane[1:5], c.lane[7:11])
        np.testing.assert_array_equal(c.pitch, notes)
        np.testing.assert_allclose(c.t, 3.12 + np.arange(len(notes)) * .3)
        fresh = c.fresh()
        for t, lane, pitch in zip(fresh.t, fresh.lane, fresh.pitch):
            pads = fresh.pad_map.at(t)
            self.assertEqual(len(set(pads)), 4)
            self.assertEqual(sorted(pads), list(pads))
            self.assertEqual(pads[lane], pitch)
        self.assertEqual(fresh.pad_map.at(0.), fresh.pad_map.at(c.t[0]))
        self.assertEqual(fresh.pad_map.at(s.end), fresh.pad_map.at(c.t[-1]))

    def test_returning_five_pitch_riff_keeps_its_last_pad_across_map_changes(self):
        riff = [60, 62, 64, 65, 67]
        s = song([(i * 30, (i + 1) * 30, m) for i, m in enumerate(riff + [69] + riff + [57])])
        c = build_chart(s, mode="along")
        np.testing.assert_array_equal(c.lane[:5], c.lane[6:11])
        self.assertEqual(c.pad_map.at(1.2), c.pad_map.at(3.0))

    def test_constant_tone_does_not_require_a_song_length_sample(self):
        c = build_chart(song([(0, 9000, 60)], n=9000), mode="along")
        self.assertEqual(len(c.t), 1)
        self.assertLessEqual(c.dur[0], 12.)

    def test_holds_ignore_drums_and_tracking_flicker_but_split_on_real_reattack(self):
        s = song([(17, 180, 69)])
        s.tone[36:44] = 81
        s.bands[17:180] = 210
        s.flags[[65, 95]] = 5
        s.bands[90:95] = 30
        s.tclr[153:155] = 20
        c = build_chart(s, mode="along")
        np.testing.assert_allclose(c.t, [.17, .95])
        np.testing.assert_allclose(c.dur, [.78, .85])
        self.assertEqual(c.lane[0], c.lane[1])

    def test_partial_learning_unknown_hops_and_silence_leave_gaps(self):
        s = song([(50, 180, 61), (320, 505, 66)])
        s.tclr[100:104] = 0
        s.tclr[180:320] = 0
        s.tclr[320:] = 32
        s.flags[::50] = 3
        c = build_chart(s, mode="along")
        np.testing.assert_allclose(c.t, [.5, 1.04])
        np.testing.assert_allclose(c.dur, [.5, .76])
        s.tone = s.tclr = None
        self.assertEqual(len(build_chart(s, mode="along").t), 0)

    def test_difficulty_removes_fast_notes_without_moving_attacks(self):
        s = song([(t, t + 10, 61 + i) for i, t in enumerate([8, 21, 43, 61, 88])])
        easy, normal, hard = [build_chart(s, d, "along") for d in ("easy", "normal", "hard")]
        self.assertLess(len(easy.t), len(normal.t))
        self.assertLess(len(normal.t), len(hard.t))
        np.testing.assert_allclose(hard.t, [.08, .21, .43, .61, .88])
        self.assertTrue(set(normal.t).issubset(hard.t))


class AlongGameTests(unittest.TestCase):
    def setUp(self):
        with patch.object(Game, "_recover_volume", staticmethod(lambda: None)):
            self.g = Game(settings={"game_mode": "along", "game_sound": "off"}, scores=Mock())
        self.g.start(diff="hard")
        self.g.sound = Mock(spec=GameSound)
        self.g.s["game_sound"] = "auto"

    def test_pads_sound_and_flash_before_sync_in_gaps_and_when_paused(self):
        g = self.g
        s = song([(212, 235, 60), (260, 302, 65)])
        for now, current, t in [(1., None, None), (2., s, 0.), (3., s, None), (4., s, 5.)]:
            g.tick(now, .01, "key", current, t)
            for lane, pitch in enumerate(g.pad_notes()):
                g.press(lane, .72, now)
                self.assertEqual(g.sound.note.call_args.args[1], pitch)
                self.assertEqual(g.sound.note.call_args.args[3], .72)
                g.release(lane)
                g.sound.release.assert_called_with((0, lane))
            g.tick(now, 0., "key", current, t)
            self.assertEqual(g.players[0].score, 0)
            self.assertTrue(g.render(np.zeros((12, 3)), np.ones((256, 3))).any())
        self.assertEqual(g.sound.note.call_count, 16)
        g.sound.click.assert_not_called()
        g.sound.dead.assert_not_called()
        g.sound.drum.assert_not_called()

    def test_hard_allows_fills_and_never_ducks_the_music(self):
        g = self.g
        s = song([(8, 56, 61), (130, 177, 69)])
        g.tick(0., 0., "key", s, 0.)
        c, p = g.chart, g.players[0]
        g.press(c.lane[0], stamp=.08)
        g.tick(.08, .08, "key", s, .08)
        self.assertEqual(c.state[0], PERFECT)
        self.assertEqual(g.sound.note.call_args.args[:2], ("pluck", 61))
        g.release(c.lane[0], stamp=.55)
        g.tick(.55, .47, "key", s, .55)
        self.assertEqual(c.hold[0], HELD)
        score = p.score
        g.press(c.lane[1], stamp=.80)
        g.tick(.80, .25, "key", s, .80)
        self.assertEqual((p.combo, p.score), (1, score))
        g.tick(1.6, .8, "key", s, 1.6)
        self.assertEqual(c.state[1], MISSED)
        self.assertEqual(g.duck, 0.)
        self.assertIsNone(g.volume)

    def test_midi_mirrored_pads_share_pitch_and_wait_for_both_releases(self):
        g = self.g
        ctrl = Controller(SimpleNamespace(s=g.s, game=g), store=Mock())
        for lane in range(4):
            g.sound.reset_mock()
            for pad in (lane, lane + 4):
                ctrl.handle(parse(0x99 | (PAD_NOTES[pad] << 8) | (84 << 16)))
                args = g.sound.note.call_args.args
                self.assertEqual(args[1], g.pad_notes()[lane])
                self.assertAlmostEqual(args[3], 84 / 127)
            ctrl.handle(parse(0x89 | (PAD_NOTES[lane] << 8)))
            g.sound.release.assert_not_called()
            ctrl.handle(parse(0x89 | (PAD_NOTES[lane + 4] << 8)))
            g.sound.release.assert_called_once_with((0, lane))

    def test_autoplay_uses_the_melody_while_free_play_survives_the_outro(self):
        g = self.g
        g.s["game_autoplay"] = True
        line = [60, 67, 65, 69, 72, 64] * 2
        s = song([(i * 25, i * 25 + 20, note) for i, note in enumerate(line)])
        for i in range(701):
            g.tick(i / 100, .01, "key", s, i / 100)
        self.assertEqual([call.args[1] for call in g.sound.note.call_args_list], line)
        self.assertEqual(g.players[0].counts[PERFECT], len(line))
        g.press(3)
        self.assertEqual(g.sound.note.call_args.args[1], g.pad_notes()[3])
        g.tick(8., 1., "key", s, 8.)
        self.assertTrue(g.result["practice"])
        g.scores.put.assert_not_called()
        g.tick(8.1, .1, "key", s, 0.)
        self.assertEqual(len(g.chart.t), len(line))

    def test_free_only_song_keeps_its_live_key_and_never_scores(self):
        g = self.g
        s = song(n=1500)
        s.tone = s.tclr = None
        g.e = SimpleNamespace(learner=SimpleNamespace(song=s, tones=SimpleNamespace(
            tone=np.full(1500, 67, np.uint8), tclr=np.full(1500, 148, np.uint8))))
        g.tick(0., 0., "key", s, 0.)
        c = g.chart
        g.tick(5., 5., "key", s, 5.)
        self.assertIs(g.chart, c)
        self.assertTrue(c.own_scale)
        self.assertEqual(g.pad_notes(), tuple(c.scale[:4]))
        g.press(0)
        g.tick(6., 1., "key", s, 6.)
        g.tick(7., 1., "", None, None)
        self.assertIsNone(g.result)
        g.scores.put.assert_not_called()

    def test_voice_overrides_percussion_respects_mute_and_preserves_intervals(self):
        g = self.g
        s = song([(125, 165, 83), (173, 205, 86), (227, 280, 91)])
        g.tick(0., 0., "key", s, 0.)
        for sound, expected in (("drums", "pluck"), ("click", "pluck"), ("bass", "bass"), ("keys", "keys")):
            g.s["game_sound"] = sound
            for i, lane in enumerate(g.chart.lane):
                g.press(lane, stamp=g.chart.t[i])
                self.assertEqual(g.sound.note.call_args.args[:2], (expected, g.pad_notes()[lane]))
                self.assertEqual(g.pad_notes()[lane], g.chart.pitch[i] - (24 if sound == "bass" else 0))
        g.s["game_sound"] = "off"
        g.sound.reset_mock()
        g.press(0)
        g.sound.note.assert_not_called()
        g.stop()
        self.assertEqual(g.sound.release.call_count, 4)

    def test_actual_synth_key_up_and_default_mode(self):
        g = self.g
        snd = g.sound = GameSound(device=False)
        g.press(2)
        self.assertGreater(abs(snd.mix(1024)).max(), .01)
        g.release(2)
        snd.mix(3000)
        self.assertFalse(snd.mix(512).any())
        g.s["game_sound"] = "off"
        g.set_mode("pads")
        g.sound = Mock(spec=GameSound)
        g.s["game_sound"] = "auto"
        g.press(0)
        g.sound.click.assert_called_once()
        g.sound.note.assert_not_called()
