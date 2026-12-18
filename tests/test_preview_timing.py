"""Verify preview and capture origins without network access or local songs."""
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from tests.test_recognition import SR, track
from tools import check_hook_audio
from wled_audio import fullsong
from wled_audio.hook_audio import _fingerprint


class PreviewTimingTests(unittest.TestCase):
    def test_wave_and_cached_fingerprint_both_report_first_sample_of_clip(self):
        clip = track(5)
        capture = np.pad(clip, (round(3.47 * SR), SR))
        env, _ = _fingerprint(capture)
        score, start, margin = fullsong.preview_match(env, clip)
        self.assertTrue(fullsong.preview_ok(score, margin))
        self.assertAlmostEqual(start, 3.47)

        # A partial map's player offset is added once, after matching.
        song = SimpleNamespace(env=env, pos0=5.81, meta={"title": "Artist – Song"})
        with patch.object(check_hook_audio.Path, "is_file", return_value=True), \
                patch.object(check_hook_audio.np, "load", return_value=clip):
            _, _, player_start, _ = check_hook_audio.clip_for(song)
        self.assertAlmostEqual(player_start, 5.81 + 3.47)

    def test_clip_can_begin_before_the_capture(self):
        env = np.random.default_rng(42).exponential(1., 4000)
        match = fullsong.preview_match(env[135:], pe=env[fullsong.PREVIEW_WARMUP:2400])
        self.assertAlmostEqual(match[1], -1.35)

    def test_untrimmed_analysis_windows_keep_their_own_origin(self):
        env = np.random.default_rng(42).exponential(1., 4000)
        match = fullsong.preview_match(env, pe=env[725:2400], skipped_hops=0)
        self.assertAlmostEqual(match[1], 7.25)
