"""Streaming beat and section checks using generated PCM only."""
import unittest

import numpy as np

from wled_audio.analysis import Analyzer


RATE = 48000
START = 0.173  # deliberately between hops and off the initial 120 BPM clock


def groove(bpm, duration=10, *, snare=False, hats=False, jitter=0, rate=RATE):
    """A bass drum over a quiet sustained note, optionally with a backbeat."""
    rng = np.random.default_rng(42)
    x = rng.normal(0, 0.002, duration * rate)
    x += 0.03 * np.sin(2 * np.pi * 225 * np.arange(len(x)) / rate)
    t = np.arange(int(0.15 * rate)) / rate
    kick = 0.8 * np.sin(2 * np.pi * 68 * t) * np.exp(-22 * t)
    hat = np.diff(rng.normal(size=len(t) + 1)) * np.exp(-76 * t)
    back = 0.3 * (np.sin(2 * np.pi * 210 * t) + rng.normal(size=len(t))) * np.exp(-36 * t)
    for i, when in enumerate(np.arange(START, duration - 0.2, 30 / bpm)):
        at = round((when + rng.normal(0, jitter)) * rate)
        if i % 2:
            hit = 0.22 * hat if hats else 0
        else:
            hit = back if snare and i % 4 == 2 else kick
        x[at:at + len(t)] += (0.65 + 0.35 * rng.random()) * hit
    return x.astype(np.float32)


def stream(a, x):
    for i in range(0, len(x), a.hop):
        a.feed(x[i:i + a.hop])
        yield a.snapshot()


class LiveBeats(unittest.TestCase):
    def test_acquires_tempo_and_phase(self):
        for bpm, rate in ((60, RATE), (93, 44100), (128, RATE), (174, RATE)):
            with self.subTest(bpm=bpm):
                a = Analyzer(rate)
                x = groove(bpm, rate=rate, hats=bpm == 128, jitter=0.005 if bpm == 174 else 0)
                frames = list(stream(a, x))
                self.assertAlmostEqual(a.bpm, bpm, delta=1)
                self.assertTrue(all(f.beat_locked for f in frames if f.t > 6))
                beats = [f.t for f in frames if f.beat and f.t > 6]
                period = 60 / bpm
                self.assertAlmostEqual(len(beats), 4 / period, delta=1)
                for t in beats:
                    error = (t - START + period / 2) % period - period / 2
                    self.assertLess(abs(error), 0.055)
                self.assertTrue(all(f.part == "verse" for f in frames))

    def test_separates_kick_and_backbeat(self):
        frames = list(stream(Analyzer(RATE), groove(120, snare=True)))
        kicks = [f.t for f in frames if f.kick]
        snares = [f.t for f in frames if f.snare]
        np.testing.assert_allclose(kicks, START + np.arange(10), atol=0.035)
        np.testing.assert_allclose(snares, START + 0.5 + np.arange(10), atol=0.035)

    def test_fill_spread_over_several_hops_above_a_sustained_bass_chord(self):
        x = groove(120, 2)
        q = 2 * np.pi * 110 * np.arange(len(x)) / RATE
        x += .3 * (np.sin(q) + .4 * np.sin(2 * q) + .55 * np.sin(1.5 * q))
        at = 1.425

        def kicks():
            return [f.t for f in stream(Analyzer(RATE), x) if f.kick and abs(f.t - at) < .15]

        self.assertFalse(kicks())
        t = np.arange(int(RATE * .16)) / RATE
        fill = .8 * np.sin(2 * np.pi * 52 * t - 20 * np.exp(-40 * t))
        i = int(at * RATE)
        x[i:i + len(t)] += fill * np.exp(-15 * t) * np.minimum(45 * t, 1)
        np.testing.assert_allclose(kicks(), [at], atol=.06)

    def test_digital_silence_between_kicks_keeps_the_grid(self):
        x = np.zeros(10 * RATE, np.float32)
        t = np.arange(RATE // 10) / RATE
        kick = 0.8 * np.sin(2 * np.pi * 68 * t) * np.exp(-22 * t)
        for when in np.arange(START, 9.9, 60 / 75):
            at = round(when * RATE)
            x[at:at + len(t)] = kick
        frames = list(stream(Analyzer(RATE), x))
        self.assertAlmostEqual(frames[-1].bpm, 75, delta=0.5)
        self.assertTrue(all(f.beat_locked and not f.silent for f in frames if f.t > 5))

    def test_isolated_kicks_arrive_once_when_gate_opens(self):
        x = np.zeros(6 * RATE, np.float32)
        t = np.arange(round(.16 * RATE)) / RATE
        kick = .8 * np.sin(2 * np.pi * 68 * t) * np.exp(-22 * t)
        # Also cover a cold start, off-hop attacks and a much softer return.
        times = [0., 1.403, 2.806, 4.209]
        for i, when in enumerate(times):
            at = round(when * RATE)
            x[at:at + len(t)] = kick * (.04 if i >= 2 else 1.)
        frames = list(stream(Analyzer(RATE), x))
        audible = [f.t for prev, f in zip(frames, frames[1:]) if prev.silent and not f.silent]
        np.testing.assert_allclose(audible, times, atol=.05)
        self.assertEqual([f.t for f in frames if f.kick], audible)
        self.assertEqual([f.t for f in frames if f.onset], audible)
        self.assertFalse(any(f.snare or f.hihat for f in frames))

    def test_quieter_passage_keeps_attacks_without_extra_drums(self):
        x = groove(120, 8, snare=True, hats=True)
        x[4 * RATE:] *= 10 ** (-24 / 20)
        frames = list(stream(Analyzer(RATE), x))[400:]
        first = 4 + START
        np.testing.assert_allclose([f.t for f in frames if f.kick], first + np.arange(4), atol=.035)
        np.testing.assert_allclose([f.t for f in frames if f.snare], first + .5 + np.arange(4), atol=.035)
        np.testing.assert_allclose([f.t for f in frames if f.onset], first + .25 * np.arange(15), atol=.035)
        hats = [f.t for f in frames if f.hihat]
        for t in first + .25 + .5 * np.arange(7):
            self.assertEqual(sum(abs(h - t) < .035 for h in hats), 1)

    def test_noise_and_sustained_bass_are_not_opening_drums(self):
        noise = np.random.default_rng(42).normal(0, .1, 4 * RATE)
        noise[RATE:] *= .015
        tone = .8 * np.sin(2 * np.pi * 68 * np.arange(RATE) / RATE)
        for x in (noise, tone):
            frames = list(stream(Analyzer(RATE), x.astype(np.float32)))
            self.assertFalse(any(f.kick or f.snare or f.hihat for f in frames))
            self.assertFalse(any(f.onset for f in frames if f.t > 1.1))

    def test_preview_seed_resolves_double_time_hats(self):
        a = Analyzer(RATE)
        a.seed_tempo(73)
        a.feed(groove(73, hats=True))
        self.assertAlmostEqual(a.bpm, 73, delta=0.5)
        self.assertTrue(a.snapshot().beat_locked)

    def test_slow_offbeat_hats_and_fast_kicks_without_a_preview(self):
        # Half time can still align perfectly with every *other* kick.
        # Check the number of pulses as well as their distance from each kick.
        for bpm, hats in ((60, True), (70, True), (190, False), (200, False)):
            with self.subTest(bpm=bpm):
                a = Analyzer(RATE)
                frames = list(stream(a, groove(bpm, hats=hats)))
                times = np.array([f.t for f in frames[500:] if f.beat and f.beat_locked])
                expected = np.arange(START, 10, 60 / bpm)
                np.testing.assert_allclose(times, expected[expected > 5], atol=0.06)
                self.assertAlmostEqual(a.bpm, bpm, delta=1)

    def test_changes_tempo_without_a_new_title(self):
        a = Analyzer(RATE)
        a.feed(groove(128, 8))
        self.assertAlmostEqual(a.bpm, 128, delta=1)
        frames = list(stream(a, groove(160, 6)))
        self.assertTrue(all(f.beat_locked and abs(f.bpm - 160) < 2 for f in frames[380:]))

    def test_steady_noise_and_sustained_note_do_not_lock(self):
        noise = np.random.default_rng(42).normal(0, 0.1, 7 * RATE)
        tone = np.sin(2 * np.pi * 440 * np.arange(7 * RATE) / RATE)
        for x in (noise, tone):
            frames = list(stream(Analyzer(RATE), x.astype(np.float32)))
            self.assertFalse(any(f.beat_locked or f.kick or f.drop for f in frames))
            self.assertEqual(frames[-1].section, "normal")

    def test_pause_and_track_change_release_lock(self):
        a = Analyzer(RATE)
        a.seed_tempo(128)
        a.feed(groove(128, 6))
        self.assertTrue(a.snapshot().beat_locked)
        a.feed(np.zeros(RATE, np.float32))
        self.assertFalse(a.snapshot().beat_locked)
        a.feed(groove(128, 6))
        self.assertTrue(a.snapshot().beat_locked)
        a.new_song()
        self.assertEqual(a.snapshot().beat_conf, 0.0)
        a.feed(groove(92, 6))
        self.assertTrue(a.snapshot().beat_locked)
        self.assertAlmostEqual(a.bpm, 92, delta=1)

    def test_build_releases_once_on_returning_kick(self):
        x = groove(120, 18)
        # Bass out at 6 s, rising upper voice from 10 s, kicks back at 14 s.
        t = np.arange(8 * RATE) / RATE
        x[6 * RATE:14 * RATE] = 0.05 * np.sin(2 * np.pi * 333 * t) * 10 ** (0.21 * np.maximum(0, t - 4))
        x[14 * RATE:] *= 0.4  # the onset leads the slower rise in mean bass power
        frames = list(stream(Analyzer(RATE), x))
        self.assertEqual(frames[900].section, "breakdown")
        self.assertTrue(all(f.section == "build" for f in frames[1300:1417]))
        np.testing.assert_allclose([f.t for f in frames if f.drop], [14 + START], atol=0.05)

    def test_accelerating_snare_roll_also_builds(self):
        x = groove(120, 18)
        rng = np.random.default_rng(42)
        t = np.arange(8 * RATE) / RATE
        x[6 * RATE:14 * RATE] = 0.12 * np.sin(2 * np.pi * 333 * t) + rng.normal(0, 0.005, len(t))
        t = np.arange(RATE // 20) / RATE
        for when in [9., 9.33, 9.66, 10., 10.33, 10.66, 10.83, 11., 11.17, 11.33, 11.5]:
            at = round(when * RATE)
            snare = 0.12 * (np.sin(2 * np.pi * 210 * t) + rng.normal(size=len(t))) * np.exp(-36 * t)
            x[at:at + len(t)] += snare
        frames = list(stream(Analyzer(RATE), x))
        self.assertEqual(frames[1060].section, "breakdown")
        self.assertEqual(frames[1150].section, "build")


if __name__ == "__main__":
    unittest.main()
