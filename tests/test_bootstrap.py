import importlib
import os
import stat
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from whisper_ui import bootstrap

POSIX = os.name == "posix"

LOCK = '''
version = 1

[[package]]
name = "flet-desktop"
version = "1.1.4"
source = { registry = "https://pypi.org/simple" }

[[package]]
name = "flet"
version = "1.1.4"
dependencies = [{ name = "httpx" }]

[[package]]
name = "httpx"
version = "1"

[[package]]
name = "torch"
version = "2"

[[package]]
name = "whisper-gui"
version = "1"
source = { virtual = "." }
dependencies = [{ name = "flet" }, { name = "flet-desktop" }, { name = "torch" }]
'''


def script(folder: Path, name: str, body: str) -> Path:
    path = folder / name
    path.write_text("#!/bin/sh\n" + body)
    path.chmod(path.stat().st_mode | stat.S_IEXEC)
    return path


class Describe(unittest.TestCase):
    def test_labels(self):
        self.assertEqual(bootstrap.describe("Resolved 85 packages in 4ms", 57), "Downloading 57 packages")
        self.assertEqual(bootstrap.describe("Resolved 85 packages in 4ms", None), "Downloading the packages")
        self.assertEqual(bootstrap.describe("Prepared 3 packages in 1s", None), "Installing the packages")
        self.assertIsNone(bootstrap.describe(" + torch==2.9.0", None))

    def skipped(self, *wanted):
        args = bootstrap.only_args(LOCK, *wanted)
        return [args[i + 1] for i, a in enumerate(args) if a == "--no-install-package"]

    def test_only_the_window_toolkit_is_installed_first(self):
        self.assertEqual(sorted(self.skipped(*bootstrap.TOOLKIT)), ["torch", "whisper-gui"])
        self.assertIn("--no-install-project", bootstrap.only_args(LOCK, "flet"))

    def test_a_package_with_dependencies_keeps_them(self):
        skipped = self.skipped("flet")
        self.assertNotIn("httpx", skipped)
        self.assertNotIn("flet", skipped)
        self.assertIn("flet-desktop", skipped)

    def test_a_package_missing_from_the_lock_gives_nothing(self):
        self.assertIsNone(bootstrap.only_args(LOCK, "nothing"))
        self.assertIsNone(bootstrap.only_args(LOCK, "flet", "nothing"))

    def test_plan_text(self):
        self.assertIn("first start", bootstrap.Plan(True, 57).text)
        self.assertIn("57 packages", bootstrap.Plan(True, 57).text)
        self.assertEqual(bootstrap.Plan(False, None).text, "Updating the components.")


@unittest.skipUnless(POSIX, "fake uv is a shell script")
class Flow(unittest.TestCase):
    def setUp(self):
        self.dir = Path(tempfile.mkdtemp())
        self.bin = self.dir / "bin"
        self.bin.mkdir()
        self.project = self.dir / "project"
        self.project.mkdir()
        (self.project / "pyproject.toml").write_text("[project]\nname='x'\nversion='0'\n")
        (self.project / "uv.lock").write_text(LOCK)
        self.app = self.project / "app.py"
        self.app.write_text("")
        patcher = mock.patch.dict(os.environ, {"PATH": f"{self.bin}{os.pathsep}/usr/bin{os.pathsep}/bin"})
        patcher.start()
        self.addCleanup(patcher.stop)
        for name in (bootstrap.RESTARTED, bootstrap.SKIP, bootstrap.ENTERED):
            os.environ.pop(name, None)
        # no window unless a test asks for one
        self.windowed = mock.patch.object(bootstrap, "_can_show_window", lambda: False)
        self.windowed.start()
        self.addCleanup(self.windowed.stop)

    def fake_uv(self, check_rc: int, sync_body: str, check_text: str = ""):
        script(self.bin, "uv", f'''
case "$*" in
  *--check*) echo "{check_text}"; exit {check_rc};;
  *sync*) {sync_body};;
esac
''')

    def run_ensure(self, entered: bool = True):
        # most tests start inside the project environment, as after the hop
        if entered:
            os.environ[bootstrap.ENTERED] = "1"
        with mock.patch.object(bootstrap, "_again") as restart:
            try:
                bootstrap.ensure(str(self.app))
            except SystemExit as exit_:
                return restart, exit_.code
        return restart, None

    def test_in_sync_does_nothing(self):
        self.fake_uv(0, "echo no sync should run >&2; exit 9")
        restart, code = self.run_ensure()
        restart.assert_not_called()
        self.assertIsNone(code)

    def test_guard_variables_skip_everything(self):
        self.fake_uv(1, "exit 9", "Would install 3 packages")
        for name in (bootstrap.RESTARTED, bootstrap.SKIP):
            with mock.patch.dict(os.environ, {name: "1"}):
                restart, code = self.run_ensure()
            restart.assert_not_called()
            self.assertIsNone(code)
        self.assertNotIn(bootstrap.RESTARTED, os.environ)

    def test_terminal_install_restarts(self):
        self.fake_uv(1, 'echo "Resolved 4 packages in 1ms"; sleep 0.3; echo "Prepared 4 packages in 1s"',
                     "Would install 4 packages")
        restart, code = self.run_ensure()
        self.assertIsNone(code)
        restart.assert_called_once()

    def test_failure_exits_with_the_error(self):
        self.fake_uv(1, 'echo "error: no matching distribution" >&2; exit 2', "Would install 1 packages")
        with mock.patch("sys.stderr") as err:
            restart, code = self.run_ensure()
        restart.assert_not_called()
        self.assertEqual(code, 1)
        self.assertIn("no matching distribution", "".join(c.args[0] for c in err.write.call_args_list))

    def test_without_uv_a_working_install_still_starts(self):
        with mock.patch.object(bootstrap.shutil, "which", lambda name: None), \
                mock.patch.object(bootstrap, "_present", lambda name: True):
            restart, code = self.run_ensure()
        self.assertIsNone(code)
        with mock.patch.object(bootstrap.shutil, "which", lambda name: None), \
                mock.patch.object(bootstrap, "_present", lambda name: False):
            restart, code = self.run_ensure()
        self.assertEqual(code, 1)

    def test_uv_that_cannot_check_never_blocks_a_working_install(self):
        self.fake_uv(2, "exit 9")
        with mock.patch.object(bootstrap, "_present", lambda name: True):
            restart, code = self.run_ensure()
        restart.assert_not_called()
        self.assertIsNone(code)

    def test_keys_are_not_passed_to_uv(self):
        with mock.patch.dict(os.environ, {"OPENAI_API_KEY": "x", "VIRTUAL_ENV": "/v", "KEEP": "1"}):
            env = bootstrap._env()
        self.assertNotIn("OPENAI_API_KEY", env)
        self.assertNotIn("VIRTUAL_ENV", env)
        self.assertEqual(env["KEEP"], "1")

    # the window itself is drawn by Dear PyGui; these replace it
    def fake_window(self, behave):
        def run(plan, progress, worker, job):
            worker.start()
            behave(progress, worker, job)
            return True
        return mock.patch.object(bootstrap, "run_window", run)

    def test_window_is_used_and_the_toolkit_installed_first(self):
        self.fake_uv(1, 'echo "Prepared 2 packages in 1s"', "Would install 2 packages")
        shown = []

        def behave(progress, worker, job):
            worker.join(10)
            shown.append(job["result"][0])

        installed = []
        with mock.patch.object(bootstrap, "_can_show_window", lambda: True), \
                mock.patch.object(bootstrap, "_present", lambda name: name == "whisper"), \
                mock.patch.object(bootstrap, "install_toolkit", lambda *a: installed.append(1) or True), \
                self.fake_window(behave):
            restart, code = self.run_ensure()
        self.assertEqual(installed, [1])
        self.assertEqual(shown, ["done"])
        restart.assert_called_once()

    def test_a_window_that_cannot_open_falls_back_to_the_terminal(self):
        self.fake_uv(1, 'echo "Prepared 1 packages in 1s"', "Would install 1 packages")
        with mock.patch.object(bootstrap, "_can_show_window", lambda: True), \
                mock.patch.object(bootstrap, "_present", lambda name: True), \
                mock.patch.object(bootstrap, "run_window", lambda *a: False):
            restart, code = self.run_ensure()
        restart.assert_called_once()

    def test_no_toolkit_falls_back_to_the_terminal(self):
        self.fake_uv(1, 'echo "Prepared 1 packages in 1s"', "Would install 1 packages")
        with mock.patch.object(bootstrap, "_can_show_window", lambda: True), \
                mock.patch.object(bootstrap, "_present", lambda name: False), \
                mock.patch.object(bootstrap, "install_toolkit", lambda *a: False), \
                mock.patch.object(bootstrap, "run_window") as window:
            restart, code = self.run_ensure()
        window.assert_not_called()
        restart.assert_called_once()

    def test_closing_the_window_cancels_and_stops_uv(self):
        marker = self.dir / "uv.pid"
        self.fake_uv(1, f'echo $$ > "{marker}"; exec sleep 60', "Would install 1 packages")

        def behave(progress, worker, job):
            time.sleep(1.0)
            progress.stop = True    # what closing the window does

        with mock.patch.object(bootstrap, "_can_show_window", lambda: True), \
                mock.patch.object(bootstrap, "_present", lambda name: True), \
                self.fake_window(behave):
            began = time.monotonic()
            restart, code = self.run_ensure()
        restart.assert_not_called()
        self.assertEqual(code, 1)
        self.assertLess(time.monotonic() - began, 10)
        with self.assertRaises(ProcessLookupError):
            os.kill(int(marker.read_text()), 0)

    def test_outside_the_project_environment_it_hops_in_first(self):
        self.fake_uv(0, "exit 9")
        with mock.patch.object(bootstrap, "_again", side_effect=SystemExit(0)) as again:
            with self.assertRaises(SystemExit):
                bootstrap.ensure(str(self.app))
        again.assert_called_once()
        self.assertEqual(again.call_args[0][3], bootstrap.ENTERED)

    def test_inside_the_project_environment_it_does_not_hop(self):
        self.fake_uv(0, "exit 9")
        env = self.project / ".venv"
        env.mkdir()
        with mock.patch.object(sys, "prefix", str(env)), \
                mock.patch.object(bootstrap, "_again") as again:
            bootstrap.ensure(str(self.app))
        again.assert_not_called()

    def test_the_hop_happens_once_even_if_the_environment_is_elsewhere(self):
        self.fake_uv(0, "exit 9")
        os.environ[bootstrap.ENTERED] = "1"
        with mock.patch.object(bootstrap, "_again") as again:
            bootstrap.ensure(str(self.app))
        again.assert_not_called()
        self.assertNotIn(bootstrap.ENTERED, os.environ)

    def test_the_hop_still_happens_when_setup_is_skipped(self):
        self.fake_uv(0, "exit 9")
        with mock.patch.dict(os.environ, {bootstrap.SKIP: "1"}), \
                mock.patch.object(bootstrap, "_again", side_effect=SystemExit(0)) as again:
            with self.assertRaises(SystemExit):
                bootstrap.ensure(str(self.app))
        again.assert_called_once()

    def test_the_hop_drops_the_script_environment_variable(self):
        script(self.bin, "uv", f'echo "$VIRTUAL_ENV|$WHISPER_GUI_ENTERED" > "{self.dir}/seen"\n')
        with mock.patch.dict(os.environ, {"VIRTUAL_ENV": "/cache/script-env"}), \
                mock.patch.object(bootstrap.os, "execve", lambda uv, cmd, env: subprocess.run([uv] + cmd[1:], env=env)):
            bootstrap._again(str(self.bin / "uv"), self.project, str(self.app), bootstrap.ENTERED)
        self.assertEqual((self.dir / "seen").read_text().strip(), "|1")

    def test_uv_installs_exactly_what_the_lock_pins(self):
        for extra in ((), ("--check",), ("--no-install-package", "torch")):
            self.assertIn("--frozen", bootstrap._sync_command("uv", self.project, *extra))
        self.assertIn("--inexact", bootstrap._sync_command("uv", self.project))

    def test_an_installer_that_crashes_ends_as_a_failure_not_a_hung_window(self):
        self.fake_uv(1, "exit 0", "Would install 1 packages")

        def behave(progress, worker, job):
            worker.join(10)
            self.assertFalse(worker.is_alive())

        with mock.patch.object(bootstrap, "_can_show_window", lambda: True), \
                mock.patch.object(bootstrap, "_present", lambda name: True), \
                mock.patch.object(bootstrap, "install", side_effect=OSError("disk full")), \
                self.fake_window(behave), mock.patch("sys.stderr") as err:
            restart, code = self.run_ensure()
        self.assertEqual(code, 1)
        self.assertIn("disk full", "".join(c.args[0] for c in err.write.call_args_list))

    def test_a_window_that_cannot_start_falls_back(self):
        import flet
        progress, job = bootstrap.Progress(), {}
        worker = threading.Thread(target=lambda: None)
        with mock.patch.object(flet, "run", side_effect=RuntimeError("no display")), \
                mock.patch("sys.stderr"):
            self.assertFalse(bootstrap.run_window(bootstrap.Plan(True, 1), progress, worker, job))
        self.assertFalse(worker.ident)

    def test_environment_path_follows_uv_project_environment(self):
        self.assertEqual(bootstrap.project_env(self.project), (self.project / ".venv").resolve())
        with mock.patch.dict(os.environ, {"UV_PROJECT_ENVIRONMENT": "elsewhere"}):
            self.assertEqual(bootstrap.project_env(self.project), (self.project / "elsewhere").resolve())

    def test_web_mode_never_opens_a_window(self):
        self.windowed.stop()
        try:
            with mock.patch.object(sys, "argv", ["whisper_GUI.py", "--web"]):
                self.assertFalse(bootstrap._can_show_window())
        finally:
            self.windowed.start()


class Importing(unittest.TestCase):
    def test_importing_the_app_never_starts_a_setup(self):
        with mock.patch.object(bootstrap, "ensure", side_effect=AssertionError("setup ran")):
            sys.modules.pop("whisper_GUI", None)
            importlib.import_module("whisper_GUI")


if __name__ == "__main__":
    unittest.main()
