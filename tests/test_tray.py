"""Check the startup tray state without starting the engine or a desktop session."""
import unittest
from types import SimpleNamespace
from unittest.mock import Mock

from wled_audio.bridge import Backend, POWER


class TrayTests(unittest.TestCase):
    def test_tray_can_start_in_every_power_mode(self):
        for key, label in POWER:
            with self.subTest(mode=key):
                settings = dict(streaming=key != "off", source=key)
                action = Mock()
                action.text.return_value = label
                backend = SimpleNamespace(settings=settings, tray=Mock(), tray_modes={key: action})
                backend._power = lambda: Backend._power(backend)
                Backend._sync_tray(backend)
                action.setChecked.assert_called_once_with(True)
                backend.tray.setToolTip.assert_called_once_with(f"RAVE · {label}")
