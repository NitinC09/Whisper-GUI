import importlib.metadata
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock
from unittest.mock import MagicMock

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
import whisper_GUI as w
from whisper_ui import whisper_info
from whisper_ui import app as application, config, engines


def in_fresh_python(code: str) -> str:
    code = f"import sys; sys.path.insert(0, {str(ROOT)!r})\n" + code
    done = subprocess.run([sys.executable, "-I", "-c", code], cwd=ROOT, capture_output=True,
                          text=True, timeout=120)
    assert done.returncode == 0, done.stderr
    return done.stdout.strip()


class Startup(unittest.TestCase):
    def test_the_window_never_loads_torch_or_whisper(self):
        # 1.7 s of the start was `import whisper`, which pulls in all of PyTorch
        out = in_fresh_python(
            "import sys, tempfile\n"
            "from pathlib import Path\n"
            "from unittest.mock import MagicMock\n"
            "import whisper_GUI as w\n"
            "w.SETTINGS_PATH = Path(tempfile.mkdtemp()) / 's.ini'\n"
            "p = MagicMock(); p.services, p.width, p.web = [], 1000, True\n"
            "import asyncio\n"
            "async def main(): w.App(p)\n"
            "asyncio.run(main())\n"
            "print('torch' in sys.modules, 'whisper' in sys.modules)")
        self.assertEqual(out, "False False")

    def test_the_tables_match_whisper_itself(self):
        out = in_fresh_python(
            "import whisper, whisper.tokenizer as t, whisper_ui.whisper_info as i\n"
            "print(dict(t.LANGUAGES) == i.languages(), dict(whisper._MODELS) == i.models())")
        self.assertEqual(out, "True True")


class Tables(unittest.TestCase):
    def setUp(self):
        whisper_info.languages.cache_clear()
        whisper_info.models.cache_clear()
        self.addCleanup(whisper_info.languages.cache_clear)
        self.addCleanup(whisper_info.models.cache_clear)

    def test_not_installed_gives_the_short_fallback_lists(self):
        with mock.patch.object(whisper_info, "package_dir", lambda: None):
            self.assertEqual(whisper_info.languages(), {})
            self.assertIn("en", engines.discover_languages())
            self.assertIn("medium", engines.discover_models())

    def test_a_file_that_changed_shape_falls_back_to_importing(self):
        folder = Path(tempfile.mkdtemp())
        (folder / "tokenizer.py").write_text("LANGUAGES = dict(en='english')\n")
        with mock.patch.object(whisper_info, "package_dir", lambda: folder):
            # not a literal: parsing gives up, importing the real package answers
            self.assertIn("en", whisper_info.languages())


class Devices(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.dir = Path(tempfile.mkdtemp())
        for target, value in ((config, ("SETTINGS_PATH", self.dir / "s.ini")),
                              (engines, ("XPU_CACHE", self.dir / "xpu.json"))):
            patcher = mock.patch.object(target, *value)
            patcher.start()
            self.addCleanup(patcher.stop)

    def page(self):
        p = MagicMock()
        p.services, p.width, p.web = [], 1000, True
        return p

    def test_no_device_probe_loads_torch_here(self):
        self.assertNotIn("torch.xpu", sys.modules)
        self.assertEqual(engines.discover_devices()[-1], ("cpu", "CPU"))

    def test_probe_is_remembered_per_torch_build(self):
        calls = []
        with mock.patch.object(engines, "_run_xpu_probe",
                               lambda: calls.append(1) or [("xpu:0", "Arc (xpu:0)")]):
            self.assertEqual(engines.probe_xpu(), [("xpu:0", "Arc (xpu:0)")])
            self.assertEqual(engines.probe_xpu(), [("xpu:0", "Arc (xpu:0)")])
            self.assertEqual(calls, [1])
            saved = json.loads(engines.XPU_CACHE.read_text())
            saved["torch"] = "0.0.0"
            engines.XPU_CACHE.write_text(json.dumps(saved))
            engines.probe_xpu()
            self.assertEqual(calls, [1, 1])

    def test_a_tampered_cache_cannot_put_other_ids_on_the_command_line(self):
        build = importlib.metadata.version("torch")
        engines.XPU_CACHE.write_text(json.dumps({"torch": build, "devices": [
            ["xpu:0", "Arc"], ["cuda:0; rm -rf ~", "x"], ["--help", "y"], 5, ["xpu:1"]]}))
        with mock.patch.object(engines, "_run_xpu_probe", side_effect=AssertionError("probed")):
            self.assertEqual(engines.probe_xpu(), [("xpu:0", "Arc")])

    async def test_a_saved_intel_gpu_survives_until_it_is_probed(self):
        config.save_settings(self.cfg_with_device("xpu:0"))
        with mock.patch.object(application, "may_have_xpu", lambda: True):
            app = w.App(self.page())
        self.assertEqual(app.cfg.device, "xpu:0")
        with mock.patch.object(application, "may_have_xpu", lambda: True), \
                mock.patch.object(application, "probe_xpu", lambda: [("xpu:0", "Arc (xpu:0)")]):
            await app._probe_accelerators()
        self.assertEqual(app.cfg.device, "xpu:0")
        self.assertIn(("xpu:0", "Arc (xpu:0)"), app.devices)
        self.assertEqual(app.devices[-1], ("cpu", "CPU"))

    async def test_a_saved_intel_gpu_that_is_gone_falls_back(self):
        config.save_settings(self.cfg_with_device("xpu:0"))
        with mock.patch.object(application, "may_have_xpu", lambda: True):
            app = w.App(self.page())
        with mock.patch.object(application, "may_have_xpu", lambda: True), \
                mock.patch.object(application, "probe_xpu", lambda: []):
            await app._probe_accelerators()
        self.assertNotEqual(app.cfg.device, "xpu:0")

    def cfg_with_device(self, device):
        cfg = config.Cfg()
        cfg.device = device
        return cfg


if __name__ == "__main__":
    unittest.main()
