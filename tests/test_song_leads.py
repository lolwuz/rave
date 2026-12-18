"""Ground truth for melodic timing, fundamental pitch and source identity."""
import json
import unittest

import numpy as np

from wled_audio.song_leads import _audible_attacks, extract


def tone(midi, seconds, sr=16000, gain=.2, harmonics=(1.,), vibrato=0.):
    time = np.arange(round(seconds * sr)) / sr
    if midi is None:
        return np.zeros(len(time), np.float32)
    pitch = midi + vibrato * np.sin(2 * np.pi * 5 * time)
    phase = np.cumsum(440 * 2 ** ((pitch - 69) / 12)) * (2 * np.pi / sr)
    return np.float32(gain * sum(w * np.sin(h * phase) for h, w in enumerate(harmonics, 1)))


class LeadTests(unittest.TestCase):
    def test_mix_onset_respects_source_order_and_keeps_quiet_legato(self):
        events = [dict(start=.1, end=.5, midi=60, label="vocal"),
                  dict(start=.5, end=1., midi=64, label="vocal"),
                  dict(start=.5, end=1., midi=69, label="instrumental")]
        energy = np.zeros((100, 52))
        energy[10:47, 20] = .2
        energy[47:, 24] = .2
        energy[:, 29] = .08
        _audible_attacks(events, energy)
        self.assertAlmostEqual(events[1]["start"], .47, delta=.015)
        self.assertEqual(events[0]["end"], events[1]["start"])
        self.assertEqual(events[2]["start"], .5)

    def test_sung_line_keeps_pickup_vibrato_and_fundamental_across_fft_batches(self):
        phrase = [None, 62, 64, 65, 69, 67, None, 67, 65, 64, 62]
        for sr in (44100, 48000):
            with self.subTest(sr=sr):
                # The loudest partial is an octave above the sung melody.
                wave = np.concatenate([tone(m, .237, sr, harmonics=(.32, 1., .5, .4), vibrato=.6)
                                       for m in phrase])
                events = extract({"vocals": wave}, sr)
                self.assertEqual([e["midi"] for e in events], [m for m in phrase if m])
                for e, i in zip(events, [i for i, m in enumerate(phrase) if m]):
                    self.assertEqual(e["label"], "vocal")
                    self.assertAlmostEqual(e["start"], i * .237, delta=.02)
                    self.assertAlmostEqual(e["end"], (i + 1) * .237, delta=.02)
                self.assertLessEqual(events[-1]["end"], len(wave) / sr)

    def test_missing_vocal_fundamental_and_a_genuine_octave_jump(self):
        phrase = [64, 62, 65, 62, 65, 62, 60]
        # A separated vowel may contain only partials, with the third loudest.
        harmonics = (0., .45, 1., .3, .85, .66)
        wave = np.concatenate([tone(m, .3, harmonics=harmonics, vibrato=.15) for m in phrase])
        events = extract({"vocals": wave}, 16000)
        self.assertEqual([e["midi"] for e in events], phrase)

        # The register estimate must still allow a real leap on a clear note.
        phrase = [57, 55, 57, 69, 57, 55, 57]
        wave = np.concatenate([tone(m, .3) for m in phrase])
        events = extract({"vocals": wave}, 16000)
        self.assertEqual([e["midi"] for e in events], phrase)

    def test_syllable_attack_resolves_semitone_timing_through_vibrato_and_bleed(self):
        time = np.arange(8000) / 16000
        envelope = np.minimum(1, time / .025) * np.minimum(1, (.5 - time) / .015) * np.exp(-.5 * time)
        line = [62, 63, 62, 63]
        wave = np.concatenate([tone(m, .5, harmonics=(.32, 1., .5, .4), vibrato=.7) * envelope
                               for m in line])
        events = extract({"vocals": wave + tone(52, 2, gain=.03)}, 16000)
        self.assertEqual([e["midi"] for e in events], line)
        for i, e in enumerate(events):
            self.assertAlmostEqual(e["start"], i * .5, delta=.02)

    def test_overlapping_hooks_follow_instrument_above_chord_and_voice_independently(self):
        riff = [72, 74, 76, 77, None, 76, 74, 72]
        backing = sum(tone(m, 2, gain=.12) for m in (48, 52, 55, 60))
        parts = {
            "other": backing + np.concatenate([tone(m, .25) for m in riff]),
            "vocals": np.concatenate([tone(m, .5) for m in (55, 57, 59, 60)]),
            "bass": tone(36, 2),
            "drums": tone(50, 2),
        }
        for audio in parts.values():
            audio.flags.writeable = False
        events = extract(parts, 16000)
        json.dumps(events, allow_nan=False)
        self.assertEqual(events, sorted(events, key=lambda e: e["start"]))
        self.assertTrue(all(0 <= e["confidence"] <= 1 for e in events))
        for label, pitches in (("vocal", [55, 57, 59, 60]), ("instrumental", riff)):
            line = [e for e in events if e["label"] == label]
            self.assertEqual([e["midi"] for e in line], [m for m in pitches if m])
            self.assertTrue(all(a["end"] <= b["start"] for a, b in zip(line, line[1:])))
        self.assertEqual(len(events), 11)

    def test_repeated_pitch_needs_another_attack(self):
        wave = np.concatenate([tone(64, .44), tone(64, .02, gain=.025), tone(64, .43),
                               tone(None, .03), tone(64, .38)])
        events = extract({"vocals": wave}, 16000)
        self.assertEqual([(e["midi"], e["start"]) for e in events], [(64, 0), (64, .46), (64, .92)])

    def test_plucks_over_continuous_accompaniment_then_a_held_note(self):
        time = np.arange(4000) / 16000
        pluck = tone(62, .25, harmonics=(1., .5, .3, .2), vibrato=.3)
        pluck *= np.minimum(1, time / .025) * np.minimum(1, (.25 - time) / .015) * np.exp(-4 * time)
        held = tone(69, 1, harmonics=(1., .5, .3, .2), vibrato=.4)
        backing = sum(tone(m, 2, gain=.06) for m in (48, 52, 55, 60))
        events = extract({"other": backing + np.r_[np.tile(pluck, 4), held]}, 16000)
        self.assertEqual([e["midi"] for e in events], [62, 62, 62, 62, 69])
        for i, e in enumerate(events):
            self.assertAlmostEqual(e["start"], i * .25, delta=.02)

    def test_partial_restrikes_follow_their_own_rises_without_a_silent_frame(self):
        time = np.arange(32000) / 16000
        starts = [0., .383, .752, 1.173, 1.69]
        envelope = np.full(len(time), .5)
        for start in starts:
            elapsed = np.maximum(0, time - start)
            envelope += .5 * np.minimum(1, elapsed / .015) * np.exp(-10 * elapsed)
        wave = tone(64, 2, harmonics=(1., .5, .3), vibrato=.3) * envelope
        bed = sum(tone(m, 2, gain=.03) for m in (48, 52, 55, 60))
        for source, samples in (("vocals", wave), ("other", wave + bed)):
            with self.subTest(source=source):
                events = extract({source: samples}, 16000)
                self.assertEqual([e["midi"] for e in events], [64] * len(starts))
                np.testing.assert_allclose([e["start"] for e in events], starts, atol=.015)

    def test_sustained_chord_swelling_in_time_stays_one_note(self):
        phase = np.arange(64000) / 16000 % .25
        envelope = .42 + .58 * np.minimum(1, phase / .035) * np.exp(-5 * phase)
        chord = tone(65, 4) + sum(tone(m, 4, gain=.035) for m in (50, 57, 60))
        events = extract({"other": chord * envelope}, 16000)
        self.assertEqual([(e["midi"], e["start"], e["end"]) for e in events], [(65, 0., 4.)])

    def test_overlapping_notes_follow_the_entering_pitch_before_the_previous_one_fades(self):
        pitches = [62, 65, 69, 67, 62]
        starts = np.arange(len(pitches)) * .45
        time = np.arange(36000) / 16000
        for source in ("vocals", "other"):
            for attack in (.01, .045, .08):
                with self.subTest(source=source, attack=attack):
                    wave = np.zeros_like(time)
                    for m, start in zip(pitches, starts):
                        t = time - start
                        envelope = np.clip(t / attack, 0, 1) * np.clip((.59 - t) / .14, 0, 1)
                        wave += tone(m, 2.25, harmonics=(1., .5, .3), vibrato=.15) * envelope
                    if source == "other":
                        wave += sum(tone(m, 2.25, gain=.03) for m in (48, 52, 55, 60))
                    events = extract({source: wave}, 16000)
                    self.assertEqual([e["midi"] for e in events], pitches)
                    self.assertEqual(events[0]["start"], 0.)
                    # Measure the middle of the incoming note's attack.
                    np.testing.assert_allclose([e["start"] for e in events[1:]], starts[1:] + attack/2, atol=.015)
                    self.assertTrue(all(a["end"] <= b["start"] for a, b in zip(events, events[1:])))

    def test_bends_and_wide_vibrato_do_not_create_extra_attacks(self):
        time = np.arange(25600) / 16000
        pitch = 62 + 2 * np.clip((time - .6) / .18, 0, 1)
        phase = np.cumsum(440 * 2 ** ((pitch - 69) / 12)) * (2 * np.pi / 16000)
        bend = .2 * (np.sin(phase) + .5 * np.sin(2 * phase) + .3 * np.sin(3 * phase))
        steps = np.r_[tone(62, .6), tone(63, .14), tone(64, .6)]
        held = tone(65, 1.5, harmonics=(1., .5, .3), vibrato=1.)
        for source in ("vocals", "other"):
            with self.subTest(source=source):
                self.assertEqual([e["midi"] for e in extract({source: bend}, 16000)], [62, 64])
                self.assertEqual([e["midi"] for e in extract({source: steps}, 16000)], [62, 63, 64])
                events = extract({source: held}, 16000)
                self.assertEqual([(e["midi"], e["start"], e["end"]) for e in events], [(65, 0., 1.5)])

    def test_rejects_leakage_percussion_noise_and_tiny_inputs(self):
        noise = np.random.default_rng(42).normal(0, .1, 32000).astype(np.float32)
        clicks = np.zeros_like(noise)
        clicks[::3200] = 1
        for parts in ({}, {"other": clicks[:0]}, {"vocals": tone(67, .06)},
                      {"drums": tone(49, 2), "bass": tone(38, 2), "vocals": tone(49, 2, gain=.01)},
                      {"vocals": noise, "other": noise}, {"other": clicks},
                      {"vocals": tone(None, 1), "other": tone(None, 1)}):
            self.assertEqual(extract(parts, 16000), [])
