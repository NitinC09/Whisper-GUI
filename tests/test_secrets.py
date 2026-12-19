import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SCRIPT = ROOT / "scripts" / "check_secrets.py"
sys.path.insert(0, str(ROOT))


def run(*paths):
    return subprocess.run([sys.executable, str(SCRIPT), *map(str, paths)],
                          capture_output=True, text=True)


class Check(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.tmp = Path(self._tmp.name)

    def tearDown(self):
        self._tmp.cleanup()

    def test_a_key_is_found_and_not_printed(self):
        fake = "sk-" + "a1b2c3d4e5" * 3     # built here so this file does not match itself
        f = self.tmp / "x.py"
        f.write_text(f'KEY = "{fake}"\n')
        r = run(f)
        self.assertEqual(r.returncode, 1)
        self.assertIn("x.py:1", r.stderr)
        self.assertNotIn(fake, r.stderr + r.stdout)

    def test_password_in_a_url_and_forbidden_files(self):
        f = self.tmp / "a.md"
        f.write_text("see http://user:hunter2@host/v1\n")  # secrets-check: ignore
        self.assertEqual(run(f).returncode, 1)
        s = self.tmp / "settings.ini"
        s.write_text("[whisper]\n")
        self.assertEqual(run(s).returncode, 1)

    def test_clean_file_passes(self):
        f = self.tmp / "ok.py"
        f.write_text('endpoint = "http://localhost:1234/v1"\nkey = os.environ.get("X")\n')
        self.assertEqual(run(f).returncode, 0)

    def test_the_repository_itself_is_clean(self):
        r = subprocess.run([sys.executable, str(SCRIPT)], capture_output=True, text=True,
                           cwd=ROOT)
        self.assertEqual(r.returncode, 0, r.stderr)


class SettingsFile(unittest.IsolatedAsyncioTestCase):
    async def test_typed_keys_are_never_written_to_the_settings_file(self):
        from unittest import mock
        from unittest.mock import MagicMock
        import whisper_GUI as w
        from whisper_ui import config
        path = self.tmp_settings = Path(tempfile.mkdtemp()) / "settings.ini"
        with mock.patch.object(config, "SETTINGS_PATH", path):
            p = MagicMock()
            p.services, p.width, p.web = [], 1000, False
            app = w.App(p)
            app.srv_key, app.llm_key = "typed-server-value", "typed-llm-value"
            app.cfg.srv_endpoint = "http://user:pw-in-url@host:1/v1?token=in-query"  # secrets-check: ignore
            app.cfg.llm_mem["openai"]["endpoint"] = "http://u:pw2@host:2/v1"  # secrets-check: ignore
            config.save_settings(app.cfg)
        text = path.read_text()
        for secret in ("typed-server-value", "typed-llm-value", "pw-in-url",
                       "in-query", "pw2"):
            self.assertNotIn(secret, text)


if __name__ == "__main__":
    unittest.main()
