"""Exercise the fullscreen mode lifecycle without changing a real display."""
import unittest
from unittest.mock import call, patch

from wled_audio.hdr10plus import GAMING, HDR10, GamingOutput


class GamingOutputTests(unittest.TestCase):
    def setUp(self):
        platform = patch("wled_audio.hdr10plus.sys.platform", "win32")
        platform.start()
        self.addCleanup(platform.stop)
        binding = patch("wled_audio.hdr10plus._NvDisplay")
        self.driver = binding.start()
        self.addCleanup(binding.stop)
        self.d = self.driver.return_value
        self.d.supported = True
        self.d.app_tonemapping.return_value = True
        self.mode = HDR10
        self.d.mode.side_effect = lambda: self.mode
        self.d.set_mode.side_effect = self.switch
        self.output = GamingOutput()
        self.addCleanup(self.output.stop)

    def switch(self, mode):
        previous, self.mode = self.mode, mode
        return previous

    def test_enter_and_release_once(self):
        self.output.start("screen")
        self.driver.assert_called_once_with("screen")
        self.assertTrue(self.output.active)
        self.assertEqual(self.mode, GAMING)
        self.output.stop()
        self.output.stop()
        self.assertFalse(self.output.active)
        self.assertEqual(self.mode, HDR10)
        self.d.close.assert_called_once()
        self.assertEqual(self.d.set_mode.call_args_list, [call(GAMING), call(HDR10)])

    def test_no_override_of_sdr_unsupported_or_gpu_tonemapped_display(self):
        for mode, supported, app in [(0, True, True), (HDR10, False, True), (HDR10, True, False)]:
            self.mode, self.d.supported = mode, supported
            self.d.app_tonemapping.return_value = app
            self.output.start("screen")
            self.assertFalse(self.output.active)
        self.d.set_mode.assert_not_called()

    def test_leave_preexisting_gaming_mode_alone(self):
        self.mode = GAMING
        self.output.start("screen")
        self.assertTrue(self.output.active)
        self.output.stop()
        self.d.set_mode.assert_not_called()

    def test_missing_driver_or_busy_display(self):
        self.driver.side_effect = OSError("driver missing")
        self.output.start("screen")
        self.assertFalse(self.output.active)
        self.driver.side_effect = None
        self.d.set_mode.side_effect = OSError("busy")
        self.output.start("screen")
        self.assertFalse(self.output.active)
        self.d.close.assert_called_once()

    def test_failed_readback_rolls_back(self):
        self.d.mode.side_effect = [HDR10, OSError(), GAMING]
        self.output.start("screen")
        self.assertFalse(self.output.active)
        self.assertEqual(self.mode, HDR10)
        self.d.close.assert_called_once()

    def test_external_change_wins(self):
        self.output.start("screen")
        self.mode = 0
        self.output.verify()
        self.assertFalse(self.output.active)
        self.d.set_mode.assert_called_once_with(GAMING)

    def test_retry_transient_restore_failure(self):
        self.output.start("screen")
        self.d.set_mode.side_effect = [OSError(), GAMING]
        self.output.stop()
        self.assertEqual(self.d.set_mode.call_args_list, [call(GAMING), call(HDR10), call(HDR10)])
