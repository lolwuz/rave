"""Runtime selection for the whole-song worker and its Windows installer."""
import hashlib
import sys
import tempfile
import unittest
import zipfile
from pathlib import Path
from unittest.mock import patch

from installer import prepare_node
from wled_audio import fullsong


class RuntimeTests(unittest.TestCase):
    def setUp(self):
        for p in (patch.object(fullsong, "_avail", None),
                  patch.object(fullsong.importlib.util, "find_spec", return_value=object()),
                  patch.object(sys, "frozen", True, create=True)):
            p.start()
            self.addCleanup(p.stop)

    def test_installed_app_and_worker_use_private_runtime_without_path(self):
        with tempfile.TemporaryDirectory() as folder:
            node = Path(folder, "RAVE folder", "node", "node.exe")
            node.parent.mkdir(parents=True)
            node.touch()
            with patch.object(fullsong, "_BUNDLED_NODE", str(node)), patch.object(fullsong.shutil, "which") as which:
                self.assertEqual(fullsong.available(), (True, ""))
                self.assertEqual(fullsong._ydl_opts()["js_runtimes"], {"node": {"path": str(node)}})
                which.assert_not_called()

    def test_damaged_install_does_not_suggest_python_commands(self):
        with patch.object(fullsong, "_BUNDLED_NODE", "missing"), patch.object(fullsong, "_deno", return_value=None), \
                patch.object(fullsong.shutil, "which", return_value=None):
            ok, reason = fullsong.available()
            self.assertFalse(ok)
            self.assertIn("Reinstall RAVE", reason)
            self.assertNotIn("pip", reason)

    def test_source_can_still_use_deno_or_node(self):
        sys.frozen = False
        for deno, node in (("deno.exe", None), (None, "node.exe")):
            with patch.object(fullsong, "_deno", return_value=deno), patch.object(fullsong.shutil, "which", return_value=node):
                expected = "deno" if deno else "node"
                self.assertEqual(fullsong._ydl_opts()["js_runtimes"], {expected: {"path": deno or node}})


class PackagingTests(unittest.TestCase):
    def test_build_verifies_cache_and_extracts_only_runtime_and_licence(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            archive = root / f"node-{prepare_node.VERSION}-win-x64.zip"
            with zipfile.ZipFile(archive, "w") as bundle:
                for name in ("node.exe", "LICENSE", "npm.cmd"):
                    bundle.writestr(f"{archive.stem}/{name}", name)
            with self.assertRaises(ValueError):
                prepare_node.prepare(root)
            self.assertFalse((root / "node.exe").exists())
            with patch.object(prepare_node, "SHA256", hashlib.sha256(archive.read_bytes()).hexdigest()):
                prepare_node.prepare(root)
            self.assertEqual((root / "node.exe").read_text(), "node.exe")
            self.assertEqual((root / "LICENSE").read_text(), "LICENSE")
            self.assertFalse((root / "npm.cmd").exists())
