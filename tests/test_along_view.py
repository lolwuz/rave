"""Play Along's visual timing at frames between engine ticks, without a display or audio device."""
import unittest
from unittest.mock import Mock, patch

from wled_audio.game import Chart, Game
from wled_audio.game_view import Field, GameView, MID_W, TILE, WHITE
from wled_audio.play_along import PadMap


class AlongViewTests(unittest.TestCase):
    def setUp(self):
        with patch.object(Game, "_recover_volume", staticmethod(lambda: None)):
            self.game = Game(settings=dict(game_sound="off", game_offset_ms=40), scores=Mock())
        self.field = Field(0., MID_W / 4, 4)
        self.now = 50.02

    def draw(self, mode="along", diff="normal"):
        g = self.game
        g.start(mode=mode, diff=diff)
        # At the last engine tick we hear .98 s. By this frame we hear 1.00 s.
        g.gt, g.g_now, g.running = 1.02, 50., True
        pads = PadMap((.99,), ((57, 60, 62, 64), (60, 62, 64, 67)), gates=(.25,))
        p = g.players[0]
        p.chart = Chart("test", "Test", diff, [1.], [1], [], 4., mode=mode,
                        pad_map=pads if mode == "along" else None, pitch=[62])
        view, painter = GameView(), Mock()
        with patch.object(view, "_font"), patch.object(view, "_note") as notes:
            view._field(painter, g, p, self.field, self.now, g.time_at(self.now), [WHITE] * 4, True)
        note_y = notes.call_args_list[0].args[3]
        line, = [rect for (rect, color), _ in painter.fillRect.call_args_list
                 if rect.width() == self.field.w and rect.height() == 2]
        return painter, note_y, line

    def test_onset_meets_line_without_clipping_the_bottom_of_the_note(self):
        for diff in ("beginner", "normal", "expert"):
            with self.subTest(diff=diff):
                painter, note_y, line = self.draw(diff=diff)
                self.assertAlmostEqual(line.center().y(), note_y)
                self.assertGreater(painter.setClipRect.call_args.args[0].bottom(), note_y + TILE / 2)

    def test_hand_change_matches_the_sound_of_a_free_tap_between_ticks(self):
        painter, _, _ = self.draw()
        g = self.game
        g.sound = Mock()
        g.s["game_sound"] = "keys"
        g.press(0, stamp=self.now)
        self.assertEqual(g.sound.note.call_args.args[1], 60)
        self.assertEqual(painter.drawText.call_args_list[0].args[-1], "C4")

    def test_kit_keeps_its_original_underline(self):
        _, note_y, line = self.draw("kit")
        self.assertAlmostEqual(line.top(), note_y + TILE / 2 + 7)
