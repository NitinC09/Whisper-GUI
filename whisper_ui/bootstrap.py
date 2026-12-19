# First-start setup: installs the project's packages with uv while a small
# window shows the progress. The window is drawn with Flet, the toolkit the app
# itself uses, so Flet is the only package installed before the rest.
# Everything else here is the standard library, because this runs before the
# packages exist. whisper_GUI.py declares itself a script with no dependencies,
# so `uv run whisper_GUI.py` does not install the project before this runs;
# this module then moves on into the project's own environment.
from __future__ import annotations

import asyncio
import importlib
import importlib.util
import os
import re
import shutil
import signal
import subprocess
import sys
import threading
import time
from collections import deque
from pathlib import Path

from whisper_ui import apikeys

TITLE = "Whisper GUI"
TOOLKIT = ("flet", "flet-desktop")
# set for the restarted process so it never checks (or loops) again
RESTARTED = "WHISPER_GUI_BOOTSTRAPPED"
# set for the hop from uv's empty script environment into the project's
ENTERED = "WHISPER_GUI_ENTERED"
SKIP = "WHISPER_GUI_NO_SETUP"

ACCENT, BG, CARD, MUTED, ERROR = "#4fd1a5", "#101216", "#272c34", "#98a0ac", "#e5484d"

class Plan:
    def __init__(self, first_run: bool, packages: int | None):
        self.first_run = first_run
        self.packages = packages

    @property
    def text(self) -> str:
        text = ("Setting up for the first start. This can take several minutes."
                if self.first_run else "Updating the components.")
        if self.packages:
            text += f" {self.packages} packages to install."
        return text


def _env() -> dict[str, str]:
    drop = set(apikeys.KEY_VARIABLES) | {"VIRTUAL_ENV"}
    return {k: v for k, v in os.environ.items() if k not in drop}


def _sync_command(uv: str, project: Path, *extra: str) -> list[str]:
    # inexact: leave extras the user added (faster-whisper, keyring) installed.
    # frozen: install exactly what uv.lock pins (with its hashes); a plain sync
    # would resolve again, fetch newer versions and rewrite uv.lock
    return [uv, "sync", "--frozen", "--inexact", "--project", str(project), *extra]


def _present(module: str) -> bool:
    return importlib.util.find_spec(module) is not None


def check(uv: str, project: Path) -> Plan | None:
    """None when the environment is complete, else what the setup will do."""
    try:
        done = subprocess.run(
            _sync_command(uv, project, "--check"), cwd=project, env=_env(),
            capture_output=True, text=True, errors="replace", timeout=60)
    except (OSError, subprocess.TimeoutExpired):
        done = None
    if done is not None and done.returncode == 0:
        return None
    if done is None or done.returncode != 1:
        # uv could not tell (old version, offline lock update): never block a working install
        return None if _present("whisper") else Plan(False, None)
    text = done.stdout + done.stderr
    found = re.search(r"Would install (\d+) package", text)
    # the hop into the project has already made the empty environment, so look for Whisper itself
    return Plan("Would create project environment" in text or not _present("whisper"),
                int(found.group(1)) if found else None)


# uv downloads everything at once and reports no percentage, so the label names
# the stage only; a package counter would be wrong for most of the wait
_STAGES = (
    ("Downloading cpython", "Downloading Python"),
    ("Using CPython", "Preparing Python"),
    ("Creating virtual environment", "Creating the environment"),
    ("Prepared", "Installing the packages"),
    ("Installed", "Finishing up"),
)


def describe(line: str, total: int | None) -> str | None:
    """The label for one line of uv's output, or None to keep the last one."""
    if line.startswith("Resolved"):
        return f"Downloading {total} packages" if total else "Downloading the packages"
    for prefix, label in _STAGES:
        if line.startswith(prefix):
            return label
    return None


def only_args(lock_text: str, *wanted: str) -> list[str] | None:
    """uv arguments that install just these packages and what they need, read from uv.lock."""
    import tomllib
    packages = {p["name"]: p for p in tomllib.loads(lock_text).get("package", [])}
    needed: set[str] = set()
    queue = list(wanted)
    while queue:
        name = queue.pop()
        if name in needed or name not in packages:
            continue
        needed.add(name)
        queue += [d["name"] for d in packages[name].get("dependencies", [])]
    if not set(wanted) <= needed:
        return None
    args = ["--no-install-project"]
    for name in sorted(packages):
        if name not in needed:
            args += ["--no-install-package", name]
    return args


def install_toolkit(uv: str, project: Path) -> bool:
    """The small first step: only the window library, at the version in uv.lock."""
    try:
        args = only_args((project / "uv.lock").read_text(encoding="utf-8"), *TOOLKIT)
    except (OSError, ValueError):
        return False
    if args is None:
        return False
    print(f"{TITLE}: preparing the setup window ...", file=sys.stderr)
    done = subprocess.run(_sync_command(uv, project, *args), cwd=project, env=_env(),
                          stdin=subprocess.DEVNULL)
    importlib.invalidate_caches()
    return done.returncode == 0 and _present(TOOLKIT[0])


class Progress:
    """What the installer reports to; the window reads `label` and `elapsed`."""

    def __init__(self):
        self.label = "Starting"
        self.elapsed = "00:00"
        self.stop = False
        self._printed = None

    def update(self, label: str, elapsed: str):
        self.label, self.elapsed = label, elapsed

    def cancelled(self) -> bool:
        return self.stop


class ConsoleProgress(Progress):
    def update(self, label: str, elapsed: str):
        super().update(label, elapsed)
        if label != self._printed:
            self._printed = label
            print(f"  {label}", file=sys.stderr)


def _stop(proc: subprocess.Popen):
    # only the uv started here, with whatever it spawned (builds of source packages)
    try:
        if os.name == "nt":
            proc.terminate()
        else:
            os.killpg(proc.pid, signal.SIGTERM)
        proc.wait(5)
    except subprocess.TimeoutExpired:
        if os.name == "nt":
            proc.kill()
        else:
            os.killpg(proc.pid, signal.SIGKILL)
        proc.wait()
    except (ProcessLookupError, PermissionError):
        pass


def _clock(seconds: float) -> str:
    seconds = int(seconds)
    return f"{seconds // 60:02d}:{seconds % 60:02d}"


def install(uv: str, project: Path, plan: Plan, progress: Progress) -> tuple[str, list[str]]:
    """Runs the sync. Returns ('done' | 'cancelled' | 'failed', last lines of uv's output)."""
    proc = subprocess.Popen(
        _sync_command(uv, project), cwd=project, env=_env(),
        stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
        text=True, errors="replace", start_new_session=(os.name != "nt"))
    state = {"label": "Starting"}
    tail: deque[str] = deque(maxlen=12)

    def read():
        for raw in proc.stdout:
            line = raw.rstrip()
            if line.strip():
                tail.append(line)
            label = describe(line, plan.packages)
            if label:
                state["label"] = label

    reader = threading.Thread(target=read, daemon=True)
    reader.start()
    began = time.monotonic()
    while proc.poll() is None:
        if progress.cancelled():
            _stop(proc)
            return "cancelled", []
        progress.update(state["label"], _clock(time.monotonic() - began))
        time.sleep(0.25)
    reader.join(5)
    return ("done" if proc.returncode == 0 else "failed"), list(tail)


def run_window(plan: Plan, progress: Progress, worker: threading.Thread,
               job: dict) -> bool:
    """Draws the setup window until the worker is done. False if it could not open."""
    try:
        import flet as ft
    except ImportError as exc:
        print(f"{TITLE}: no setup window ({exc}); using the terminal.", file=sys.stderr)
        return False

    async def start(page: ft.Page):
        page.title = TITLE
        page.theme_mode = ft.ThemeMode.DARK
        page.theme = page.dark_theme = ft.Theme(color_scheme_seed=ACCENT)
        page.bgcolor = BG
        page.padding = 28
        # a tiling window manager may ignore the size, so the content centres itself
        page.vertical_alignment = ft.MainAxisAlignment.CENTER
        page.horizontal_alignment = ft.CrossAxisAlignment.CENTER
        page.window.width, page.window.height = 520, 290
        page.window.resizable = False
        page.window.maximizable = False
        dismissed = asyncio.Event()

        intro = ft.Text(plan.text, size=13, color=MUTED)
        # no value: an endless bar, because uv reports no percentage
        bar = ft.ProgressBar(color=ACCENT, bgcolor=CARD)
        status = ft.Text(progress.label, size=13, color=MUTED, max_lines=6)
        cancel = ft.OutlinedButton("Cancel", on_click=lambda _: setattr(progress, "stop", True))
        close = ft.FilledButton("Close", visible=False, on_click=lambda _: dismissed.set())
        page.add(ft.Column([
            ft.Text(f"Setting up {TITLE}", size=24, weight=ft.FontWeight.BOLD),
            intro, ft.Container(height=2), bar, status, ft.Container(height=2),
            ft.Row([cancel, close]),
        ], spacing=12, width=460))
        page.update()

        worker.start()
        while worker.is_alive():
            status.value = f"{progress.label}  \u00b7  {progress.elapsed}"
            page.update()
            await asyncio.sleep(0.3)
        outcome, tail = job["result"]
        if outcome == "failed":
            bar.value = 0
            bar.color = ERROR
            intro.value, intro.color = "Setting up failed.", ERROR
            status.value, status.color = "\n".join(tail[-5:]), ERROR
            cancel.visible, close.visible = False, True
            page.window.height = 380
            page.update()
            await dismissed.wait()
        await page.window.destroy()

    try:
        ft.run(start)
    except Exception as exc:
        if not worker.ident:
            print(f"{TITLE}: no setup window ({exc}); using the terminal.", file=sys.stderr)
            return False
    # the window was closed while uv still ran: that is a cancel
    progress.stop = True
    return True


def _can_show_window() -> bool:
    if "--web" in sys.argv[1:]:
        return False
    if sys.platform.startswith("linux"):
        return bool(os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY"))
    return True


def _run(uv: str, project: Path, plan: Plan) -> tuple[str, list[str]]:
    if _can_show_window() and (_present(TOOLKIT[0]) or install_toolkit(uv, project)):
        progress, job = Progress(), {}

        def work():
            try:
                job["result"] = install(uv, project, plan, progress)
            except Exception as exc:
                # without a result the window would never close
                job["result"] = ("failed", [f"{type(exc).__name__}: {exc}"])

        worker = threading.Thread(target=work, daemon=True)
        if run_window(plan, progress, worker, job):
            worker.join(15)
            return job.get("result", ("cancelled", []))
        if worker.is_alive():
            progress.stop = True
            worker.join(15)
    print(f"{TITLE}: {plan.text}", file=sys.stderr)
    return install(uv, project, plan, ConsoleProgress())


def project_env(project: Path) -> Path:
    chosen = os.environ.get("UV_PROJECT_ENVIRONMENT")
    return (project / chosen if chosen else project / ".venv").resolve()


def _again(uv: str, project: Path, script: str, flag: str):
    """Runs the script again inside the project's environment, without syncing it."""
    # uv's script environment is not the project's; leaving it set makes uv warn
    env = {k: v for k, v in os.environ.items() if k != "VIRTUAL_ENV"}
    env[flag] = "1"
    command = [uv, "run", "--no-sync", "--project", str(project), "python", script, *sys.argv[1:]]
    if os.name == "nt":
        raise SystemExit(subprocess.call(command, env=env))
    os.execve(uv, command, env)


def ensure(script: str):
    """Installs what is missing, then restarts the app inside the finished environment."""
    if os.environ.pop(RESTARTED, None):
        return
    entered = os.environ.pop(ENTERED, None)
    script = str(Path(script).resolve())
    project = Path(script).parent
    if not (project / "pyproject.toml").is_file():
        return
    uv = shutil.which("uv")
    if uv is None:
        if not _present("whisper"):
            print(f"{TITLE}: uv is not installed, so the packages cannot be set up.\n"
                  "Install it from https://docs.astral.sh/uv/ and start again.", file=sys.stderr)
            raise SystemExit(1)
        return
    if not entered and Path(sys.prefix).resolve() != project_env(project):
        _again(uv, project, script, ENTERED)
    if os.environ.get(SKIP):
        return
    plan = check(uv, project)
    if plan is None:
        return
    outcome, tail = _run(uv, project, plan)
    if outcome == "cancelled":
        print(f"{TITLE}: setup cancelled; it continues on the next start.", file=sys.stderr)
        raise SystemExit(1)
    if outcome == "failed":
        print(f"{TITLE}: setting up failed.\n" + "\n".join(tail[-8:]), file=sys.stderr)
        raise SystemExit(1)
    _again(uv, project, script, RESTARTED)
