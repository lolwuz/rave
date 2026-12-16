"""Exercise the model and update paths without network access or running setup."""
import hashlib
import io
import os
import ssl
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

from wled_audio import discogs, downloads, updates
from wled_audio.bridge import Backend


def response(data, length=None):
    stream = io.BytesIO(data)
    stream.status = 200
    stream.headers = {"Content-Length": str(len(data) if length is None else length)}
    return stream


class DownloadTests(unittest.TestCase):
    def test_public_roots_without_windows_store(self):
        downloads.tls_context.cache_clear()
        self.addCleanup(downloads.tls_context.cache_clear)
        empty = ssl.SSLContext(ssl.PROTOCOL_TLS_CLIENT)
        with patch("ssl.create_default_context", return_value=empty):
            context = downloads.tls_context()
        self.assertGreater(context.cert_store_stats()["x509_ca"], 0)
        self.assertEqual(context.verify_mode, ssl.CERT_REQUIRED)
        self.assertTrue(context.check_hostname)

    def test_https_is_required_even_after_redirect(self):
        with self.assertRaises(ValueError):
            downloads.open_https("http://example.org")
        with self.assertRaises(OSError):
            downloads._HTTPSOnly().redirect_request(None, None, 302, "", {}, "http://example.org")

    def test_maest_download_and_progress(self):
        with tempfile.TemporaryDirectory() as folder, patch.object(discogs, "MODEL_DIR", folder):
            model = discogs.DiscogsModel("maest")
            progress = []
            with patch.object(downloads, "open_https", side_effect=[response(b"{}"), response(b"model")]):
                model.download(progress.append)
            self.assertTrue(model.present())
            self.assertEqual(progress, [1.0])
            self.assertEqual(Path(model.path).read_bytes(), b"model")

    def test_short_download_keeps_previous_model(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "model"
            path.write_bytes(b"old")
            with patch.object(downloads, "open_https", return_value=response(b"short", 99)):
                with self.assertRaises(OSError):
                    downloads.download("https://example.org", path)
            self.assertEqual(path.read_bytes(), b"old")
            self.assertEqual(list(path.parent.iterdir()), [path])


class UpdateTests(unittest.TestCase):
    def setUp(self):
        name = "RAVE-Setup-1.10.0.exe"
        self.asset = dict(name=name, state="uploaded", size=5,
                          browser_download_url=f"{updates.RELEASES}/v1.10.0/{name}",
                          digest="sha256:" + hashlib.sha256(b"setup").hexdigest())
        self.data = dict(tag_name="v1.10.0", draft=False, prerelease=False, assets=[self.asset])

    def test_only_newer_stable_versions(self):
        self.assertEqual(updates.newer_release(self.data, "1.9.9").version, "1.10.0")
        for current in ("1.10.0", "1.11.0", "2.0.0"):
            self.assertIsNone(updates.newer_release(self.data, current))
        for flag in ("prerelease", "draft"):
            self.assertIsNone(updates.newer_release({**self.data, flag: True}, "1.0.0"))

    def test_reject_untrusted_or_unverifiable_assets(self):
        for key, value in [("browser_download_url", "https://example.org/setup.exe"),
                           ("name", "other.exe"), ("digest", None), ("size", 0), ("state", "open")]:
            with self.subTest(key=key), patch.dict(self.asset, {key: value}):
                with self.assertRaises(ValueError):
                    updates.newer_release(self.data, "1.9.9")

    def test_only_verified_installer_is_kept(self):
        release = updates.newer_release(self.data, "1.9.9")
        with tempfile.TemporaryDirectory() as folder, patch.dict(os.environ, LOCALAPPDATA=folder):
            for bad in (b"wrong", b"tiny", b"toolarge"):
                with patch.object(downloads, "open_https", return_value=response(bad)):
                    with self.assertRaises(OSError):
                        updates.fetch(release, None)
                self.assertFalse(updates.installer_path().exists())
            with patch.object(downloads, "open_https", return_value=response(b"setup")):
                path = updates.fetch(release, None)
            self.assertEqual(path.read_bytes(), b"setup")
            updates.clean_up()
            self.assertFalse(path.exists())

    def test_failed_install_keeps_app_running(self):
        backend = SimpleNamespace(_shut=False, live=Mock(), toast=Mock(), quit_app=Mock())
        with patch.object(updates, "launch", side_effect=OSError) as launch:
            Backend._on_fetched(backend, None, "Download failed")
            launch.assert_not_called()
            Backend._on_fetched(backend, Path("setup"), "")
            launch.assert_called_once()
            backend.quit_app.assert_not_called()
        with patch.object(updates, "launch"):
            Backend._on_fetched(backend, Path("setup"), "")
            backend.quit_app.assert_called_once()

    def test_automatic_check_respects_preference(self):
        backend = SimpleNamespace(settings={"check_updates": False}, _release=None, checkUpdates=Mock())
        Backend._auto_check(backend)
        backend.checkUpdates.assert_not_called()
        backend.settings["check_updates"] = True
        Backend._auto_check(backend)
        backend.checkUpdates.assert_called_once()
