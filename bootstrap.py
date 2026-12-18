# First-start setup: installs the project's packages with uv while a small
# window shows the progress. The window is drawn with Dear PyGui (a 3 MB wheel
# with no dependencies), so it is the only package installed before the rest.
# Everything else here is the standard library, because this runs before the
# packages exist. whisper_GUI.py declares itself a script with no dependencies,
# so `uv run whisper_GUI.py` does not install the project before this runs;
# this module then moves on into the project's own environment.
from __future__ import annotations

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

import apikeys

TITLE = "Whisper GUI"
TOOLKIT = "dearpygui"
# set for the restarted process so it never checks (or loops) again
RESTARTED = "WHISPER_GUI_BOOTSTRAPPED"
# set for the hop from uv's empty script environment into the project's
ENTERED = "WHISPER_GUI_ENTERED"
SKIP = "WHISPER_GUI_NO_SETUP"

ACCENT, BG, CARD, MUTED, ERROR = (79, 209, 165), (16, 18, 22), (39, 44, 52), (152, 160, 172), (229, 72, 77)
FONTS = (
    "/usr/share/fonts/TTF/DejaVuSans.ttf", "/usr/share/fonts/dejavu/DejaVuSans.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", "/usr/share/fonts/noto/NotoSans-Regular.ttf",
    "/System/Library/Fonts/Helvetica.ttc", "C:/Windows/Fonts/segoeui.ttf",
)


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


def only_args(lock_text: str, package: str) -> list[str] | None:
    """uv arguments that install just one package and what it needs, read from uv.lock."""
    import tomllib
    packages = {p["name"]: p for p in tomllib.loads(lock_text).get("package", [])}
    needed: set[str] = set()
    queue = [package]
    while queue:
        name = queue.pop()
        if name in needed or name not in packages:
            continue
        needed.add(name)
        queue += [d["name"] for d in packages[name].get("dependencies", [])]
    if package not in needed:
        return None
    args = ["--no-install-project"]
    for name in sorted(packages):
        if name not in needed:
            args += ["--no-install-package", name]
    return args


def install_toolkit(uv: str, project: Path) -> bool:
    """The small first step: only the window library, at the version in uv.lock."""
    try:
        args = only_args((project / "uv.lock").read_text(encoding="utf-8"), TOOLKIT)
    except (OSError, ValueError):
        return False
    if args is None:
        return False
    print(f"{TITLE}: preparing the setup window ...", file=sys.stderr)
    done = subprocess.run(_sync_command(uv, project, *args), cwd=project, env=_env(),
                          stdin=subprocess.DEVNULL)
    importlib.invalidate_caches()
    return done.returncode == 0 and _present(TOOLKIT)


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


def _theme(dpg):
    with dpg.theme() as theme:
        with dpg.theme_component(dpg.mvAll):
            core = dpg.mvThemeCat_Core
            dpg.add_theme_color(dpg.mvThemeCol_WindowBg, BG, category=core)
            dpg.add_theme_color(dpg.mvThemeCol_Text, (235, 238, 242), category=core)
            dpg.add_theme_color(dpg.mvThemeCol_PlotHistogram, ACCENT, category=core)
            dpg.add_theme_color(dpg.mvThemeCol_FrameBg, CARD, category=core)
            dpg.add_theme_color(dpg.mvThemeCol_Button, CARD, category=core)
            dpg.add_theme_color(dpg.mvThemeCol_ButtonHovered, (58, 66, 77), category=core)
            dpg.add_theme_color(dpg.mvThemeCol_ButtonActive, (75, 85, 99), category=core)
            dpg.add_theme_style(dpg.mvStyleVar_FrameRounding, 8, category=core)
            dpg.add_theme_style(dpg.mvStyleVar_FramePadding, 14, 8, category=core)
            dpg.add_theme_style(dpg.mvStyleVar_WindowPadding, 28, 26, category=core)
            dpg.add_theme_style(dpg.mvStyleVar_ItemSpacing, 10, 14, category=core)
    return theme


def _draw(dpg, plan: Plan, progress: Progress):
    heading = None
    for path in FONTS:
        if os.path.exists(path):
            with dpg.font_registry():
                dpg.bind_font(dpg.add_font(path, 17))
                heading = dpg.add_font(path, 27)
            break
    else:
        dpg.set_global_font_scale(1.35)

    with dpg.window(tag="main", no_title_bar=True, no_move=True, no_resize=True,
                    no_close=True, no_scrollbar=True):
        dpg.add_text(f"Setting up {TITLE}", tag="title")
        dpg.add_text(plan.text, wrap=480, color=MUTED, tag="intro")
        dpg.add_progress_bar(tag="bar", width=-1, height=18)
        dpg.add_text(progress.label, tag="label", color=MUTED, wrap=480)
        dpg.add_button(label="Cancel", tag="cancel", width=110,
                       callback=lambda: setattr(progress, "stop", True))
        dpg.add_button(label="Close", tag="close", width=110, show=False,
                       callback=lambda: dpg.stop_dearpygui())
    if heading:
        dpg.bind_item_font("title", heading)
    dpg.bind_theme(_theme(dpg))
    dpg.set_primary_window("main", True)
    dpg.show_viewport()


def run_window(plan: Plan, progress: Progress, worker: threading.Thread,
               job: dict) -> bool:
    """Draws the setup window until the worker is done. False if it could not open."""
    dpg = None
    try:
        import dearpygui.dearpygui as dpg
        dpg.create_context()
        dpg.create_viewport(title=TITLE, width=540, height=300, resizable=False,
                            max_width=540, max_height=420, clear_color=BG)
        dpg.setup_dearpygui()
        _draw(dpg, plan, progress)
    except Exception as exc:
        print(f"{TITLE}: no setup window ({exc}); using the terminal.", file=sys.stderr)
        if dpg is not None:
            try:
                dpg.destroy_context()
            except Exception:
                pass
        return False
    worker.start()

    began = time.monotonic()
    shown_result = False
    while dpg.is_dearpygui_running():
        if worker.is_alive():
            dpg.set_value("label", f"{progress.label}  \u00b7  {progress.elapsed}")
            # a sweep, not a percentage: uv reports none
            dpg.set_value("bar", ((time.monotonic() - began) % 2.4) / 2.4)
        elif "result" in job:
            outcome, tail = job["result"]
            if outcome != "failed":
                break
            if not shown_result:
                shown_result = True
                dpg.set_value("bar", 0.0)
                dpg.configure_item("cancel", show=False)
                dpg.configure_item("close", show=True)
                dpg.configure_item("intro", color=ERROR)
                dpg.set_value("intro", "Setting up failed.")
                dpg.set_value("label", "\n".join(tail[-5:]))
                dpg.configure_item("label", color=ERROR)
                dpg.set_viewport_height(400)
        dpg.render_dearpygui_frame()
    # the window was closed while uv still ran: that is a cancel
    progress.stop = True
    dpg.destroy_context()
    return True


def _can_show_window() -> bool:
    if "--web" in sys.argv[1:]:
        return False
    if sys.platform.startswith("linux"):
        return bool(os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY"))
    return True


def _run(uv: str, project: Path, plan: Plan) -> tuple[str, list[str]]:
    if _can_show_window() and (_present(TOOLKIT) or install_toolkit(uv, project)):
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
