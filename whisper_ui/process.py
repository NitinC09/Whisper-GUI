# Running a program and reading its output: the worker thread that owns the
# child process, and the log that cleans up its lines. No UI.
from __future__ import annotations

import os
import re
import signal
import subprocess
import threading
import time
from typing import Optional

from whisper_ui import apikeys
from whisper_ui import llm_translate as lt

try:
    import pty
    import select
    HAVE_PTY = True
except ImportError:  # Windows
    HAVE_PTY = False


WARNING_KEYWORDS = ("UserWarning", "FutureWarning", "DeprecationWarning",
                    "FP16 is not supported", "Performing inference on CPU")
MAX_LOG_LINES = 5000
# "[00:01.000 --> 00:03.000]  text"
STAMPED = re.compile(r"\s*\[[^\]]*-->[^\]]*\]\s*(.*)")


class ProcessWorker(threading.Thread):
    # emit(kind, payload) is called from this thread; the app hands it
    # over to the event loop
    def __init__(self, cmd: list[str], emit, env: Optional[dict] = None):
        super().__init__(daemon=True)
        self.cmd, self.emit, self.extra_env = cmd, emit, env or {}
        self._proc: Optional[subprocess.Popen] = None
        self._stopped = False

    # the whole process group, not just the child: the runner starts whisper.cpp
    # and ffmpeg, which would otherwise keep running after Stop
    def stop(self):
        self._stopped = True
        p = self._proc
        if not p or p.poll() is not None:
            return
        if os.name == "nt":
            subprocess.run(["taskkill", "/T", "/F", "/PID", str(p.pid)], capture_output=True)
            return
        try:
            os.killpg(p.pid, signal.SIGTERM)
        except ProcessLookupError:
            return

        def escalate():
            for _ in range(20):
                time.sleep(0.1)
                try:
                    os.killpg(p.pid, 0)
                except ProcessLookupError:
                    return
            try:
                os.killpg(p.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
        threading.Thread(target=escalate, daemon=True).start()

    def run(self):
        self._run_pty() if HAVE_PTY else self._run_pipe()

    def _spawn(self, **kw) -> bool:
        # the programs started here get no key variables from the shell, only the
        # one the job passes on purpose
        env = {k: v for k, v in os.environ.items() if k not in apikeys.KEY_VARIABLES}
        env.update({"PYTHONUNBUFFERED": "1", **self.extra_env})
        try:
            self._proc = subprocess.Popen(self.cmd, env=env, **kw)
            return True
        except Exception as e:
            self.emit("text", f"[ERROR launching process: {e}]\n")
            self.emit("done", 1)
            return False

    def _finish(self):
        try:
            code = self._proc.wait() if self._proc else 1
        except Exception:
            code = 1
        self.emit("done", code)

    # whisper only writes its tqdm progress when attached to a terminal
    def _run_pty(self):
        master, slave = pty.openpty()
        if not self._spawn(stdout=slave, stderr=slave, stdin=slave,
                           bufsize=0, start_new_session=True, close_fds=True):
            os.close(master)
            os.close(slave)
            return
        os.close(slave)
        try:
            while not self._stopped:
                if master in select.select([master], [], [], 0.1)[0]:
                    try:
                        data = os.read(master, 4096)
                    except OSError:
                        break
                    if not data:
                        break
                    self.emit("text", data.decode("utf-8", errors="replace"))
        finally:
            try:
                os.close(master)
            except OSError:
                pass
        self._finish()

    def _run_pipe(self):
        # its own group (POSIX) or console group (Windows), so Stop reaches the children
        group = ({"creationflags": subprocess.CREATE_NEW_PROCESS_GROUP} if os.name == "nt"
                 else {"start_new_session": True})
        if not self._spawn(stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                           bufsize=1, text=True, **group):
            return
        try:
            for line in self._proc.stdout:
                if self._stopped:
                    break
                self.emit("text", line)
        except Exception as e:
            self.emit("text", f"[GUI error reading output: {e}]\n")
        self._finish()


# the translator only calls put() on its queue
class Bridge:
    def __init__(self, emit):
        self.put = emit


class Log:
    # whisper's tqdm bar, or "progress = 42%" from whisper.cpp and the runner
    PCT = re.compile(r"(\d{1,3})%\||progress\s*=\s*(\d{1,3})%")

    def __init__(self):
        self.reset()

    def reset(self, hide_wordless: bool = False):
        self.hide_wordless = hide_wordless
        self.clean: list[str] = []
        self.lines: list[str] = []
        self.cur = ""
        self.warnings: list[str] = []
        self.pct: Optional[int] = None

    # a bare \r (tqdm) rewrites the current line instead of adding one
    def feed(self, text: str):
        for i, seg in enumerate(text.replace("\r\n", "\n").split("\n")):
            if i > 0:
                self._end_line()
            if "\r" in seg:
                parts = [p for p in seg.split("\r") if p]
                if parts:
                    self.cur = parts[-1]
            else:
                self.cur += seg
            if m := self.PCT.search(self.cur):
                self.pct = min(100, int(m.group(1) or m.group(2)))
        if len(self.lines) > MAX_LOG_LINES:
            del self.lines[:len(self.lines) - MAX_LOG_LINES]

    def _end_line(self):
        if any(k in self.cur for k in WARNING_KEYWORDS):
            self.warnings.append(self.cur.strip())
        else:
            self.clean.append(self.cur.strip())
            m = STAMPED.match(self.cur)
            if not (self.hide_wordless and m and not lt._needs_translation(m.group(1))):
                self.lines.append(self.cur)
        self.cur = ""

    def text(self) -> str:
        return "\n".join(self.lines + ([self.cur] if self.cur else []))
