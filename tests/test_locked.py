import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock
from unittest.mock import MagicMock

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from whisper_ui import apikeys
import whisper_GUI as w
from whisper_ui import config, process


def page():
    p = MagicMock()
    p.services, p.width, p.web = [], 1000, True
    return p


class Locked(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.settings = Path(tempfile.mkdtemp()) / "settings.ini"
        patcher = mock.patch.object(config, "SETTINGS_PATH", self.settings)
        patcher.start()
        self.addCleanup(patcher.stop)

    def owner_app(self):
        # the owner's saved server address
        app = w.App(page())
        app.cfg.srv_endpoint = "http://owner-server:8080/v1"
        config.save_settings(app.cfg)
        return app

    async def test_visitor_cannot_redirect_the_owners_key(self):
        self.owner_app()
        app = w.App(page(), locked=True)
        app.cfg.engine = "server"
        app.section = "model"
        app._show()
        field = app.fields["srv_endpoint"]
        self.assertTrue(field.read_only)
        field.on_change(MagicMock(control=MagicMock(value="http://evil.example/v1")))
        self.assertEqual(app.cfg.srv_endpoint, "http://owner-server:8080/v1")
        with mock.patch.dict(os.environ, {"WHISPER_GUI_SERVER_KEY": "owner-secret"}):
            self.assertEqual(await app._key("server"), "owner-secret")
        app.cfg.audio = "/tmp/a.wav"
        argv = app.cfg.command()
        self.assertEqual(argv[argv.index("--endpoint") + 1], "http://owner-server:8080/v1")

    async def test_visitor_cannot_choose_programs_or_save(self):
        app = w.App(page(), locked=True)
        c = app.cfg
        c.exe, c.cpp_exe, c.extra, c.audio = "/bin/evil", "/bin/evil2", "--evil", "/tmp/a.wav"
        self.assertNotIn("evil", c.whisper_program())
        self.assertNotIn("evil", c.cpp_program())
        self.assertNotIn("--evil", c.command())
        before = self.settings.exists()
        config.save_settings(c)
        self.assertEqual(self.settings.exists(), before)

    async def test_visitor_is_not_offered_the_keyring(self):
        app = w.App(page(), locked=True)
        with mock.patch.object(apikeys, "keyring_available", return_value=True):
            labels = [getattr(c, "label", "") for c in app._key_controls("server", "")]
        self.assertNotIn("Remember in the system keyring", labels)

    async def test_programs_do_not_inherit_key_variables(self):
        out = []
        worker = process.ProcessWorker(
            [sys.executable, "-c",
             "import os; print(os.environ.get('OPENAI_API_KEY'), os.environ.get('WGUI_API_KEY'))"],
            lambda kind, payload=None: out.append(payload) if kind == "text" else None,
            {"WGUI_API_KEY": "job-key"})
        with mock.patch.dict(os.environ, {"OPENAI_API_KEY": "sk-shell"}):
            worker.start()
            worker.join(10)
        self.assertIn("None job-key", "".join(out))


if __name__ == "__main__":
    unittest.main()
