"""Play Along timing, foreground selection and hand changes on older maps."""
from unittest import TestCase
from unittest.mock import Mock, patch

import numpy as np

from tests.test_play_along import song
from wled_audio.analysis import F_HI, F_LO, NB
from wled_audio.game import Game, build_chart
from wled_audio.hooks import _simplify
from wled_audio.musical_timeline import Timeline


def events(line, starts, length=.22, label=""):
    return [dict(start=a, end=a+length, midi=m, confidence=.95, label=label) for m, a in zip(line, starts)]


def band(midi):
    return np.searchsorted(np.geomspace(F_LO, F_HI, NB+1)[1:-1], 440 * 2 ** ((midi-69)/12))


def level(vocals=-60, bass=-10, other=-26):
    return [dict(start=0., end=8., dbfs=dict(bass=bass, other=other, vocals=vocals, drums=-14))]


class AttackTests(TestCase):
    def test_spectral_notes_converge_on_irregular_pitch_attacks_in_capture_time(self):
        s = song(pos0=2.345)
        # 40 ms spectral frames can start before or after a real attack.
        starts = [.48, 1.08, 1.60, 2.12]
        line = [60, 69, 64, 72]
        attacks = [53, 105, 163, 209]
        s.timeline = Timeline(s, dict(notes=events(line, starts, length=.38)))
        for m, a in zip(line, attacks):
            # Centre of the 43 ms trailing window passes the attack one
            # hop later. An unrelated kick arrives just before the note.
            s.bands[a:a+4, band(m)] = [25, 115, 215, 248]
            s.bands[a+4:a+32, band(m)] = 248
            s.bands[a-4:a+1, 1] = 255
            s.flags[a-4] = 3
        c = build_chart(s, mode="along")
        np.testing.assert_array_equal(c.pitch, line)
        np.testing.assert_allclose(c.t-s.pos0, np.array(attacks)/100., atol=.0101)

    def test_percussion_and_broadband_burst_cannot_drag_a_legato_change(self):
        s = song()
        s.timeline = Timeline(s, dict(melody=events([60, 65], [.37, .98], .52, "vocal")))
        s.bands[:, band(60)] = 210
        s.bands[34:44, 1] = 255
        s.bands[102:113, :] = 180
        s.flags[[34, 102]] = 5
        c = build_chart(s, mode="along")
        np.testing.assert_allclose(c.t, [.37, .98])

    def test_one_sustained_pitch_is_not_a_ladder_of_repeated_taps(self):
        s = song([(20, 72, 69), (90, 156, 69), (169, 214, 69)])
        s.timeline = Timeline(s, dict(notes=events([69], [.2], length=1.94)))
        s.bands[20:214, band(69)] = 205
        c = build_chart(s, mode="along")
        np.testing.assert_allclose(c.t, [.2])
        np.testing.assert_allclose(c.dur, [1.94])
        s.bands[83:90, band(69)] = 10
        s.flags[90] = 1
        c = build_chart(s, mode="along")
        np.testing.assert_allclose(c.t, [.2, .90], atol=.02)

    def test_dominant_moving_bass_beats_faint_overtones_and_uses_same_fingers(self):
        s = song(pos0=.27)
        line = [33, 45, 38, 36] * 3
        starts = [.17 + .39*i for i in range(len(line))]
        data = dict(bassline=events(line, starts, length=.28), stem_levels=level(),
                    melody=events([81]*len(line), starts, length=.14, label="instrumental"))
        s.timeline = Timeline(s, data)
        c = build_chart(s, mode="along")
        np.testing.assert_array_equal(c.pitch, line)
        np.testing.assert_allclose(c.t-s.pos0, starts)
        np.testing.assert_array_equal(c.lane, [0, 3, 2, 1]*3)
        with patch.object(Game, "_recover_volume"):
            game = Game(settings={"game_mode":"along", "game_sound":"bass"}, scores=Mock())
        game.players[0].chart = c
        for i, lane in enumerate(c.lane):
            self.assertEqual(game.voice(c, i, lane), ("bass", line[i]))
            self.assertEqual(game.pad_notes(c.t[i])[lane], line[i])

    def test_steady_sub_bass_and_octave_bleed_cannot_displace_a_vocal(self):
        starts = [.15+i*.39 for i in range(8)]
        vocal = [60, 65, 64, 62]*2
        for line, levels in (([33, 34]*4, level()), ([33, 45, 38, 36]*2, level(vocals=-8))):
            s = song()
            s.timeline = Timeline(s, dict(bassline=events(line, starts), stem_levels=levels,
                                          melody=events(vocal, starts, label="vocal")))
            c = build_chart(s, mode="along")
            np.testing.assert_array_equal(c.pitch, vocal)
            np.testing.assert_allclose(c.t, starts)

    def test_simplifying_a_run_preserves_both_outer_accents(self):
        notes = [(11, 23, 60, .86), (23, 35, 61, 1.05), (35, 47, 62, .88)]
        self.assertEqual([a for a, *_ in _simplify(notes, "normal")], [11, 35])
        self.assertEqual([a for a, *_ in _simplify(notes, "hard")], [11, 23, 35])
