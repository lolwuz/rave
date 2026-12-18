"""Exercise the same player clock through analysis, shaders, pad mapping and scoring."""
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock, patch

import numpy as np

from tests.test_play_along import song
from wled_audio.analysis import Features
from wled_audio.game import Chart, DIFF_KEYS, Game, GOOD, MISSED, PERFECT, build_chart
from wled_audio.musical_timeline import Timeline, TimelineLoader
from wled_audio.song_data import VERSION
from wled_audio.visualizer import LOOK_KEYS, VisState


def phrase():
    return [dict(start=i*.24+.08, end=i*.24+.32, midi=33-i%2, confidence=.9) for i in range(24)]


class TimelineTests(unittest.TestCase):
    def test_require_same_generation_and_retry_when_sidecar_arrives(self):
        with tempfile.TemporaryDirectory() as root:
            s = song()
            s.path = Path(root)/"track.npz"
            s.meta["learned_at"] = 1.
            loader = TimelineLoader()
            path = s.path.with_suffix(".analysis.json")
            s.path.with_suffix(".ready.json").write_text("{}")
            data = dict(key="test", version=VERSION, complete=True, learned_at=1., bassline=phrase())
            for override in (dict(key="other"), dict(learned_at=2.), dict(version=-1), dict(complete=False)):
                path.write_text(json.dumps({**data, **override}))
                self.assertIsNone(Timeline.load(s))
            loader.update(s, 1)
            loader.worker.join()
            self.assertFalse(hasattr(s, "timeline"))
            path.write_text(json.dumps(data))
            loader.update(s, 5)
            loader.worker.join()
            self.assertEqual(len(s.timeline.bass.events), 24)

    def test_invalid_quiet_and_outside_notes(self):
        s = song(pos0=101.)
        levels = dict(vocals=-21., drums=-22., other=-20., bass=-64.)
        line = Timeline(s, dict(bassline=[{}, *phrase(), dict(start=7, end=9, midi=37, confidence=.3),
                                           dict(start=11, end=12, midi=40)],
                                stem_levels=[dict(start=0, end=1, dbfs=levels)]))
        self.assertIsNone(line.bass.at(101.3))
        self.assertIsNone(line.bass.at(108.5))
        self.assertAlmostEqual(line.bass.upcoming(101.).start, 102.04)
        self.assertEqual(len(line.bass.between(101., 102.5)), 2)

    def test_seek_rebuilds_history_and_loss_of_sync_clears_the_shader(self):
        s = song(pos0=41.)
        line = Timeline(s, dict(bassline=phrase(), chords=[dict(start=1, end=4, tones=["A","C","E"], quality="minor")]))
        state = VisState()
        def render(t, clock):
            state.push(t, np.ones((60,3)), None, Features(silent=False), 0.,
                       dict(timeline=line if clock else None, song_position=clock))
            return np.frombuffer(state.uniforms(t,.016,(800,450),(800,450),LOOK_KEYS.index("bass"),
                                                False,1.,1.,False), np.float32)
        a = render(1.,43.)
        self.assertGreater(a[341], .5)
        self.assertAlmostEqual(a[438], .75)
        render(1.02,47.)
        np.testing.assert_array_equal(a[340:440], render(1.04,43.)[340:440])
        self.assertFalse(render(1.06,None)[340:].any())

    def test_visual_chord_mask_inversion_and_missing_data(self):
        line = Timeline(song(pos0=4), dict(chords=[
            dict(start=0, end=2, tones=["C", "E", "G"]),
            dict(start=2, end=4, tones=["F", "G#", "C", "D#"], inversion=1, quality="minor"),
            dict(start=4, end=5, tones=["G", "B", "D"], confidence=.29)]))
        a, b, empty = np.zeros((3, 28))
        line.visual_parts(a, 5.)
        line.visual_parts(b, 7.)
        line.visual_parts(empty, 8.)
        self.assertFalse(empty.any())
        self.assertEqual(list(np.flatnonzero(b[16:])), [0, 3, 5, 8])
        self.assertLess(np.linalg.norm(a[8:10]-b[8:10]), .6)
        self.assertEqual(tuple(a[10:12]), (1., 0.))
        self.assertEqual(tuple(b[10:12]), (-1., 1.))

    def test_lead_focus_requires_a_moving_instrumental_phrase(self):
        notes = [dict(start=i*.4, end=i*.4+.3, midi=60+i) for i in range(5)]
        def sample(label="Instrumental", pitches=notes, instruments=("Electric guitar",), **kwargs):
            line = Timeline(song(), dict(notes=pitches, voices=[dict(start=0, end=4, label=label)],
                            instruments=[dict(start=0, end=2, instruments=instruments)], **kwargs))
            out = np.zeros(28)
            line.visual_parts(out, 1.21)
            return out
        focus = sample()
        self.assertTrue(0 < focus[12] <= .46)
        self.assertGreater(focus[14], 0.)
        self.assertGreater(focus[15], 0.)
        self.assertFalse(sample("Vocal")[12])
        self.assertFalse(sample(pitches=[dict(n, start=0.) for n in notes])[12])
        self.assertFalse(sample(instruments=["Piano", "Guitar"])[12])
        self.assertFalse(sample(stem_levels=[dict(start=0, end=3,
                         dbfs=dict(vocals=-21, drums=-22, other=-50, bass=-24))])[12])
        for conf, duration, tagged in ((.1, 3., False), (.9, 1., False), (.7, 3., True)):
            out = sample(solos=[dict(start=.5, end=.5+duration, label="Piano solo", confidence=conf)])
            self.assertEqual(out[14] < 0, tagged)
            self.assertEqual(out[12] > .7, tagged)

    def test_cast_remains_active_under_game_and_resets_at_seek(self):
        line = Timeline(song(), dict(instruments=[dict(start=0, end=2, instruments=[
            "Electric guitar", "Electric piano", "Strings", "Synthesizer", "Flute", "Bass", "Drums"])]))
        state = VisState()
        def render(t, clock, game=0):
            state.push(t, np.ones((60, 3)), None, Features(silent=False), 0.,
                       dict(timeline=line, song_position=clock))
            return np.frombuffer(state.uniforms(t, .016, (800,450), (800,450), 1,
                                                False, 1., 1., False, game=game), np.float32)[460:]
        out = render(1., 1.)
        self.assertEqual(list(np.flatnonzero(out)), [0, 1, 2, 3, 4, 6, 7])
        self.assertEqual(list(np.flatnonzero(render(1.02, 1.02, game=1.))), [0, 1, 2, 3, 4, 6, 7])
        self.assertFalse(render(1.04, 5.).any())

    def test_overlapping_notes_and_stem_evidence(self):
        s = song()
        line = Timeline(s, dict(notes=[dict(start=0, end=1, midi=60), dict(start=.1, end=.5, midi=64)],
                                instruments=[dict(start=0, end=1, instruments=["Electric guitar","Piano"],
                                                  evidence={"Electric guitar":.38, "Piano":.03})]))
        self.assertEqual(len(line.notes.between(.15,.16)), 2)
        out = np.zeros(108)
        line.write(out,.2)
        self.assertGreater(out[104],out[105])


class PerformanceTests(unittest.TestCase):
    def setUp(self):
        with patch.object(Game, "_recover_volume", lambda self: None):
            self.g = Game(settings=dict(game_mode="bass", game_teach=False, game_sound="off"), scores=Mock())
        self.s = song(pos0=2.)
        self.s.timeline = Timeline(self.s, dict(bassline=phrase()))

    def test_two_note_hook_is_stable_and_uses_actual_pitch(self):
        counts = []
        for diff in DIFF_KEYS:
            c = build_chart(self.s,diff,"bass")
            counts.append(len(c.t))
            for t, lane, pitch in zip(c.t, c.lane, c.pitch):
                self.assertEqual(c.pad_map.at(t)[lane], pitch)
                self.assertTrue(any(abs(t-e.start)<.001 for e in self.s.timeline.bass.events))
            for pitch in set(c.pitch):
                self.assertEqual(len(set(c.lane[c.pitch==pitch])),1)
            self.assertEqual(self.g.voice(c,0,0), ("bass", c.pitch[0]))
        self.assertEqual(counts, sorted(counts))
        self.assertGreater(counts[-1],counts[0])

    def test_guide_can_arrive_after_free_play_and_pause(self):
        g,s = self.g,self.s
        line,s.timeline=s.timeline,None
        g.start()
        g.tick(1,.01,"test",s,0.)
        self.assertEqual(len(g.chart.t),0)
        s.timeline=line
        g.tick(1.02,.02,"test",s,.02)
        self.assertGreater(len(g.chart.t),0)
        self.assertIn(33,g.pad_notes(2.08))
        self.assertFalse(g.chart.optional.any())
        g.tick(1.04,.02,"test",s,None)
        self.assertFalse(g.running)
        g.tick(1.06,.02,"test",s,5.)
        self.assertEqual(g.players[0].counts[MISSED],0)

    def test_fast_pair_reserves_late_tap_before_hold(self):
        g = self.g
        p = g.players[0]
        p.chart = Chart("test","test","expert",[1.,1.12],[1,1],[],5.,mode="bass",dur=[0.,.75])
        g.running=True
        g.g_now=g.gt=1.1
        g._judge(p,1,1.,1.064)
        g._judge(p,1,1.,1.106)
        self.assertEqual(list(p.chart.state), [GOOD,PERFECT])
        self.assertEqual(p.holding[1],1)

    def test_harmony_improvisation_and_chord_targets(self):
        s = self.s
        s.timeline = Timeline(s,dict(chords=[dict(start=0,end=2,tones=["A","C","E"]),
                                             dict(start=2,end=4,tones=["F","A","C"])]))
        c = build_chart(s,"normal","harmony")
        self.assertEqual(list(c.t),[2,2,4,4])
        self.assertEqual([x%12 for x in c.pad_map.at(3.)],[9,0,4,9])
        self.assertEqual([x%12 for x in c.pad_map.at(4.)],[5,9,0,5])
        self.assertTrue(np.all(c.dur < 2))

    def test_practice_and_team_bonus(self):
        g,s = self.g,self.s
        g.start()
        g.tick(2,.01,"test",s,0.)
        self.assertFalse(g.practice_target("missed"))
        g.chart.state[2] = MISSED
        self.assertTrue(g.practice_target("missed"))
        self.assertEqual(g.loop[0],g.chart.t[2])
        self.assertTrue(g.players[0].practice_run)
        g.set_mode("band")
        for p in g.players:
            p.combo=10
        g._team_bonus()
        self.assertEqual([p.multiplier() for p in g.players],[4,4])
        g.players[1].combo=0
        g._team_bonus()
        self.assertEqual([p.multiplier() for p in g.players],[2,1])
