#!/usr/bin/env python3
# /// script
# requires-python = ">=3.13"
# dependencies = []
# ///
# The GUI: a sidebar with a bottom dock that holds Execute, progress and the
# output log. Runs the whisper CLI, or one of the other engines.
# Desktop: `uv run whisper_GUI.py`; from a phone or another PC:
# `uv run whisper_GUI.py --web` and open the printed URL.
# The block above makes uv treat this file as a script with no packages, so it
# does not install the project first: bootstrap.py does, with a progress window.
from __future__ import annotations

import argparse
import asyncio
import configparser
import os
import functools
import importlib.metadata
import importlib.util
import json
import platform
import re
import secrets
import shlex
import shutil
import subprocess
import sys
import signal
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import bootstrap

# before the first third-party import: on a fresh clone nothing is installed yet
if __name__ == "__main__":
    bootstrap.ensure(__file__)

import flet as ft

import apikeys
import fileportal
import filebrowser
import llm_translate as lt
import whisper_info

try:
    import pty
    import select
    HAVE_PTY = True
except ImportError:  # Windows
    HAVE_PTY = False

ACCENT = "#4fd1a5"
# fixed surfaces, so the look does not depend on the Material seed colour
BG, SIDE, CARD, LINE, MUTED = "#101216", "#15181d", "#1a1e24", "#272c34", "#98a0ac"
TEXT, SELECTED = "#e8eaee", "#222831"
TASKS = ["transcribe", "translate"]
OUTPUT_FORMATS = ["txt", "vtt", "srt", "tsv", "json", "all"]
STRIP_EXTS = OUTPUT_FORMATS[:-1] + ["doc", "docx", "pdf", "csv", "mp3", "wav", "mp4"]
WARNING_KEYWORDS = ("UserWarning", "FutureWarning", "DeprecationWarning",
                    "FP16 is not supported", "Performing inference on CPU")
SETTINGS_PATH = Path.home() / ".config" / "whisper-gui" / "settings.ini"
DEFAULT_OUTPUT_DIR = Path.home() / "Whisper-Transcripts"
MEDIA_FILTER = [("Audio and video", [(1, "audio/*"), (1, "video/*")]),
                ("All files", [(0, "*")])]
MEDIA_EXTS = ["wav", "mp3", "m4a", "flac", "ogg", "mkv", "mp4", "webm"]
MAX_LOG_LINES = 5000
SAVED_KEYS = ("exe", "audio", "outdir", "outname", "extra", "task", "format", "model",
              "language", "device", "temperature", "beam_size", "best_of", "patience",
              "prompt", "threads", "engine", "model_dir", "fw_model", "fw_compute",
              "cpp_exe", "cpp_model", "srv_endpoint", "srv_model", "file_dialog")
SAVED_FLAGS = ("adv", "word_ts", "fp16", "cond_prev", "verbose", "drop_wordless", "remember_key")
ENGINES = {"whisper": "Whisper", "faster": "faster-whisper",
           "cpp": "whisper.cpp", "server": "Server"}
ENGINE_NOTES = {
    "whisper": "OpenAI Whisper: official models or your own .pt files.",
    "faster": "faster-whisper (CTranslate2): quicker and lighter on VRAM.",
    "cpp": "A whisper.cpp program with a ggml model file; no Python needed.",
    "server": "A local server with an OpenAI-style audio API. The audio file is "
              "uploaded to the address below.",
}
FW_SIZES = ["tiny", "base", "small", "medium", "large-v3", "turbo", "distil-large-v3"]
FW_COMPUTE = ["auto", "float16", "int8", "int8_float16", "float32"]
RUNNER = Path(__file__).with_name("transcribe_runner.py")
MODEL_PT = [("Whisper model", [(0, "*.pt")]), ("All files", [(0, "*")])]
MODEL_GGML = [("ggml model", [(0, "*.bin"), (0, "*.gguf")]), ("All files", [(0, "*")])]
# one look for every single-line input, so rows line up
FIELD = dict(dense=True)
# what a remote visitor may not change: where keys and files are sent
OWNER_ONLY = {"srv_endpoint"}
# short hints on hover, only for options whose name alone does not explain them
TIPS = {
    "outdir": "Leave blank to save next to the input file",
    "outname": "Leave blank to use the input file's name",
    "model_dir": "Where Whisper keeps its model files",
    "fw_model": "A model name, or the path to a CTranslate2 model folder",
    "cpp_exe": "The whisper.cpp program, usually whisper-cli",
    "srv_endpoint": "The server's base address, usually ending in /v1",
    "srv_model": "The model id exactly as the server names it",
    "temperature": "Randomness while decoding. 0 is the most predictable",
    "beam_size": "Candidates kept while decoding. More is slower, often more accurate",
    "best_of": "Candidates tried when sampling with a temperature above 0",
    "patience": "How long beam search keeps looking. Above 1 is slower",
    "prompt": "Names or terms Whisper should spell this way",
    "threads": "CPU threads to use. Blank lets Whisper decide",
    "extra": "Passed to whisper as they are, after everything above",
    "word_ts": "Timing for every word. Slower",
    "cond_prev": "Uses the text so far as context. Turn off if lines start repeating",
    "fp16": "Half precision, faster on a GPU. Turn off on a CPU",
    "verbose": "Print each line as it is decoded",
    "drop_wordless": "Removes lines like *** or music notes from the files",
    "llm_unload": "Unloads the model from memory when translation ends",
    "llm_batch": "How many lines go in one request",
    "llm_seconds": "How many seconds of audio go in one request",
    "fw_compute": "Number precision. Auto is float16 on a GPU, int8 on a CPU",
    "device": "The hardware that runs the model",
}
GAP = 12   # one spacing for everything inside a card
SEND_PER = {"lines": "Lines", "time": "Seconds"}
# "[00:01.000 --> 00:03.000]  text"
STAMPED = re.compile(r"\s*\[[^\]]*-->[^\]]*\]\s*(.*)")

_FALLBACK_LANGS = ["en", "es", "fr", "de", "it", "nl", "pt",
                   "ru", "zh", "ja", "ko", "ar", "hi"]
_FALLBACK_MODELS = ["tiny", "base", "small", "medium", "large", "turbo"]
_VRAM_BY_KEYWORD = {"tiny": 1, "base": 1, "small": 2,
                    "medium": 5, "large": 10, "turbo": 6}


# ==========================================================
#  Whisper / hardware discovery (no UI)
# ==========================================================
@functools.cache
def _nvidia_smi_gpus() -> tuple[tuple[int, str, float], ...]:
    # nvidia-smi in a throwaway process: touching torch.cuda here would
    # reserve GPU memory for as long as the GUI runs
    exe = shutil.which("nvidia-smi")
    if not exe:
        return ()
    try:
        out = subprocess.run(
            [exe, "--query-gpu=index,name,memory.total",
             "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=5, check=True).stdout
    except Exception:
        return ()
    gpus = []
    for line in out.strip().splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) != 3:
            continue
        try:
            gpus.append((int(parts[0]), parts[1], float(parts[2]) / 1024))
        except ValueError:
            continue
    return tuple(gpus)


def discover_languages() -> list[str]:
    if languages := whisper_info.languages():
        return ["auto"] + sorted(languages, key=lambda c: languages[c].lower())
    return ["auto"] + _FALLBACK_LANGS


def language_label(code: str) -> str:
    if code == "auto":
        return "Auto-detect"
    name = whisper_info.languages().get(code)
    return f"{name.title()} ({code})" if name else code


def discover_models() -> list[str]:
    return list(whisper_info.models()) or list(_FALLBACK_MODELS)


# turbo before large: "large-v3-turbo" is the fast one
_HINTS = (("turbo", "Fast, near-best"), ("tiny", "Fastest"), ("base", "Fast"),
          ("small", "Balanced"), ("medium", "Accurate"), ("large", "Best"))


def model_hint(model: str) -> str:
    hint = next((h for k, h in _HINTS if k in model), "")
    if ".en" in model:
        hint = f"{hint} · EN" if hint else "EN"
    return hint


def model_vram_gb(model: str) -> int:
    # a local file is judged by its name, not by the folders above it
    name = Path(model).stem if model.endswith(".pt") else model
    for kw, gb in _VRAM_BY_KEYWORD.items():
        if kw in name:
            return gb
    # a custom file without a size in its name: judge by the checkpoint's size
    if model.endswith(".pt") and Path(model).is_file():
        gb = Path(model).stat().st_size / 1e9
        return 1 if gb < 0.5 else 2 if gb < 1.1 else 5 if gb < 2.2 else 10
    return 1


# whisper saves each official model as the basename of its download URL
def _official_files() -> dict[str, str]:
    return {k: os.path.basename(v) for k, v in whisper_info.models().items()}


def whisper_cache_dir(model_dir: str = "") -> Path:
    if model_dir:
        return Path(model_dir).expanduser()
    return Path(os.getenv("XDG_CACHE_HOME", Path.home() / ".cache")) / "whisper"


def is_downloaded(model: str, model_dir: str = "") -> bool:
    fn = _official_files().get(model)
    return bool(fn) and (whisper_cache_dir(model_dir) / fn).exists()


# .pt files in the model folder that are not official models, plus ones added by hand
def scan_local(model_dir: str, extra: list[str]) -> list[Path]:
    official = set(_official_files().values())
    found = [p for p in sorted(whisper_cache_dir(model_dir).glob("*.pt"))
             if p.name not in official]
    for f in extra:
        if (p := Path(f)).is_file() and p not in found:
            found.append(p)
    return found


def fw_available() -> bool:
    return importlib.util.find_spec("faster_whisper") is not None


def fw_models() -> dict[str, str]:
    try:
        from faster_whisper.utils import _MODELS
        return dict(_MODELS)
    except Exception:
        return {}


def fw_downloaded(name: str) -> bool:
    repo = fw_models().get(name)
    root = Path(os.getenv("HF_HUB_CACHE") or
                Path(os.getenv("HF_HOME", Path.home() / ".cache" / "huggingface")) / "hub")
    return bool(repo) and (root / ("models--" + repo.replace("/", "--"))).exists()


def find_cpp() -> Optional[Path]:
    # not the old name "main": it is too generic to run without being asked
    for name in ("whisper-cli", "whisper-cpp"):
        if found := shutil.which(name):
            return Path(found)
    for p in (Path.home() / "whisper.cpp" / "build" / "bin" / "whisper-cli",):
        if p.exists():
            return p
    return None


def discover_devices() -> list[tuple[str, str]]:
    # nothing here may import torch: that is 1.7 s of start-up (see probe_xpu)
    devices = [(f"cuda:{i}", f"{n} (cuda:{i})") for i, n, _ in _nvidia_smi_gpus()]
    if sys.platform == "darwin" and platform.machine() == "arm64":
        devices.append(("mps", "Apple Silicon (mps)"))
    devices.append(("cpu", "CPU"))
    return devices


def may_have_xpu() -> bool:
    # an Intel GPU is the only one torch's xpu backend can use
    if sys.platform.startswith("linux"):
        return any(p.read_text().strip() == "0x8086"
                   for p in Path("/sys/class/drm").glob("card*/device/vendor") if p.is_file())
    return sys.platform == "win32"


_XPU_PROBE = ("import torch\n"
              "if getattr(torch, 'xpu', None) and torch.xpu.is_available():\n"
              "    for i in range(torch.xpu.device_count()):\n"
              "        print(i, torch.xpu.get_device_name(i), sep='\\t')\n")


XPU_CACHE = Path(os.getenv("XDG_CACHE_HOME", Path.home() / ".cache")) / "whisper-gui" / "xpu.json"


def _valid_xpu(entries) -> list[tuple[str, str]]:
    # the ids end up in the command line, so only the exact shape is accepted
    return [(d[0], str(d[1])) for d in entries
            if isinstance(d, (list, tuple)) and len(d) == 2 and isinstance(d[0], str)
            and re.fullmatch(r"xpu:\d+", d[0])]


def probe_xpu() -> list[tuple[str, str]]:
    # the answer only changes with the torch build, so it is remembered: a probe
    # loads torch, which costs about two seconds of CPU
    try:
        build = importlib.metadata.version("torch")
    except importlib.metadata.PackageNotFoundError:
        return []
    try:
        saved = json.loads(XPU_CACHE.read_text(encoding="utf-8"))
        if saved.get("torch") == build:
            return _valid_xpu(saved["devices"])
    except (OSError, ValueError, KeyError, TypeError, AttributeError):
        pass
    found = _run_xpu_probe()
    try:
        XPU_CACHE.parent.mkdir(parents=True, exist_ok=True)
        XPU_CACHE.write_text(json.dumps({"torch": build, "devices": found}), encoding="utf-8")
    except OSError:
        pass
    return found


def _run_xpu_probe() -> list[tuple[str, str]]:
    # a separate program, like nvidia-smi: loading torch here would freeze the window
    # and keep hundreds of MB in this process
    try:
        out = subprocess.run([sys.executable, "-c", _XPU_PROBE], capture_output=True, text=True,
                             timeout=60, stdin=subprocess.DEVNULL).stdout
    except Exception:
        return []
    found = []
    for line in out.splitlines():
        index, _, name = line.partition("\t")
        if index.isdigit() and name:
            found.append((f"xpu:{index}", f"{name} (xpu:{index})"))
    return found


def device_vram(device_id: str) -> Optional[float]:
    if not device_id.startswith("cuda"):
        return None
    try:
        idx = int(device_id.split(":")[1])
    except (IndexError, ValueError):
        return None
    return next((gb for i, _, gb in _nvidia_smi_gpus() if i == idx), None)


def find_whisper() -> Optional[Path]:
    cwd = Path.cwd()
    for v in (cwd / ".venv", cwd / "venv"):
        for b in ("bin", "Scripts"):
            for name in ("whisper", "whisper.exe"):
                if (p := v / b / name).exists():
                    return p
    found = shutil.which("whisper")
    return Path(found) if found else None


# ==========================================================
#  Settings and command building (no UI)
# ==========================================================
@dataclass
class Cfg:
    exe: str = ""
    audio: str = ""
    outdir: str = ""
    outname: str = ""
    task: str = "translate"
    language: str = "auto"
    model: str = "medium"
    engine: str = "whisper"
    model_dir: str = ""
    fw_model: str = "medium"
    fw_compute: str = "auto"
    cpp_exe: str = ""
    cpp_model: str = ""
    srv_endpoint: str = "http://localhost:8080/v1"
    srv_model: str = ""
    file_dialog: str = "builtin"
    remember_key: bool = False
    # a page reachable from other machines: programs are never taken from the form
    locked: bool = False
    device: str = "cpu"
    format: str = "txt"
    extra: str = ""
    adv: bool = False
    temperature: str = ""
    beam_size: str = ""
    best_of: str = ""
    patience: str = ""
    prompt: str = ""
    threads: str = ""
    word_ts: bool = False
    fp16: bool = True
    cond_prev: bool = True
    verbose: bool = True
    drop_wordless: bool = True
    llm_engine: str = "whisper"
    llm_send_per: str = "lines"
    llm_batch: int = 25
    llm_seconds: int = 60
    llm_unload: bool = True
    # endpoint and model are remembered per provider
    llm_mem: dict = field(default_factory=lambda: {
        p: {"endpoint": lt.LLM_DEFAULT_ENDPOINT[p], "model": lt.LLM_DEFAULT_MODEL[p]}
        for p in ("openai", "anthropic")})
    last_dirs: dict = field(default_factory=dict)
    local_files: list = field(default_factory=list)

    def outdir_path(self) -> Path:
        if self.outdir:
            return Path(self.outdir).expanduser()
        if self.audio:
            parent = Path(self.audio).expanduser().parent
            if parent.exists():
                return parent
        return DEFAULT_OUTPUT_DIR

    # with an LLM, Whisper only transcribes and "language" is the target
    def llm_active(self) -> bool:
        return self.task == "translate" and self.llm_engine != "whisper"

    def target(self) -> tuple[str, str]:
        return self.language, whisper_info.languages().get(self.language, self.language).title()

    def client(self, api_key: str) -> lt.LLMClient:
        eng = self.llm_engine
        mem = self.llm_mem[eng]
        return lt.LLMClient(eng, mem["endpoint"] or lt.LLM_DEFAULT_ENDPOINT[eng],
                            mem["model"], api_key)

    def _runner_command(self, dry_run: bool):
        # faster-whisper, whisper.cpp and the server go through transcribe_runner.py
        task = "transcribe" if self.llm_active() else self.task
        lang = "auto" if self.llm_active() else self.language
        model = {"faster": self.fw_model, "cpp": self.cpp_model, "server": self.srv_model}[self.engine]
        argv = [sys.executable, str(RUNNER), "--backend", self.engine, "--audio", self.audio,
                "--outdir", str(self.outdir_path()), "--formats", ",".join(self.formats()),
                "--model", model, "--task", task, "--language", lang]
        if self.engine == "faster":
            argv += ["--device", self.device, "--compute-type", self.fw_compute]
        elif self.engine == "cpp":
            argv += ["--cpp-exe", self.cpp_program()]
        else:
            argv += ["--endpoint", self.srv_endpoint]
        # only the options the Advanced page shows for this engine
        if self.adv:
            uses = {"faster": {"--temperature", "--beam-size", "--best-of", "--patience",
                               "--prompt"},
                    "cpp": {"--prompt", "--threads"},
                    "server": {"--temperature", "--prompt"}}[self.engine]
            for flag, val in (("--temperature", self.temperature),
                              ("--beam-size", self.beam_size),
                              ("--best-of", self.best_of), ("--patience", self.patience),
                              ("--prompt", self.prompt), ("--threads", self.threads)):
                if flag in uses and val.strip():
                    argv += [flag, val.strip()]
            if self.word_ts and self.engine != "server":
                argv.append("--word-timestamps")
            if not self.cond_prev and self.engine == "faster":
                argv.append("--no-condition")
        return " ".join(shlex.quote(x) for x in argv) if dry_run else argv

    def whisper_program(self) -> str:
        if self.locked:
            return str(find_whisper() or "whisper")
        return self.exe or "whisper"

    def cpp_program(self) -> str:
        if self.locked:
            return str(find_cpp() or "whisper-cli")
        return self.cpp_exe or "whisper-cli"

    def vram_need(self) -> int:
        if self.engine == "whisper":
            return model_vram_gb(self.model)
        return model_vram_gb(self.model_name())

    # the model the active engine runs, for the summary line and the VRAM check
    def model_name(self) -> str:
        if self.engine == "faster":
            return self.fw_model
        if self.engine == "cpp":
            return Path(self.cpp_model).name if self.cpp_model else "no model file"
        if self.engine == "server":
            return self.srv_model or "server"
        return Path(self.model).stem if self.model.endswith(".pt") else self.model

    def formats(self) -> list[str]:
        return OUTPUT_FORMATS[:-1] if self.format == "all" else [self.format]

    def command(self, dry_run: bool = False):
        if not self.audio:
            return "[choose an input file]" if dry_run else None
        if self.engine != "whisper":
            return self._runner_command(dry_run)
        exe = self.whisper_program()
        if (p := Path(exe)).is_dir():
            for name in ("whisper", "whisper.exe"):
                if (p / name).exists():
                    exe = str(p / name)
                    break
        task = "transcribe" if self.llm_active() else self.task
        argv = [exe, self.audio, "--model", self.model, "--task", task,
                "--output_dir", str(self.outdir_path()), "--device", self.device]
        if self.model_dir:
            argv += ["--model_dir", str(Path(self.model_dir).expanduser())]
        if not self.llm_active() and self.language != "auto":
            argv += ["--language", self.language]
        if self.format != "all":
            argv += ["--output_format", self.format]
        # advanced options only count while the mode is on
        if self.adv:
            for flag, val in (("--temperature", self.temperature),
                              ("--beam_size", self.beam_size),
                              ("--best_of", self.best_of),
                              ("--patience", self.patience),
                              ("--initial_prompt", self.prompt),
                              ("--threads", self.threads)):
                # threads only count on a CPU
                if val.strip() and not (flag == "--threads" and self.device != "cpu"):
                    argv += [flag, val.strip()]
            if self.word_ts:
                argv += ["--word_timestamps", "True"]
            if not self.fp16 and self.device != "cpu":
                argv += ["--fp16", "False"]
            if not self.cond_prev:
                argv += ["--condition_on_previous_text", "False"]
            if not self.verbose:
                argv += ["--verbose", "False"]
        if self.extra.strip() and not self.locked:
            try:
                argv += shlex.split(self.extra)
            except ValueError:
                argv += self.extra.split()
        return " ".join(shlex.quote(x) for x in argv) if dry_run else argv


def load_settings(cfg: Cfg):
    cp = configparser.ConfigParser(interpolation=None)
    try:
        cp.read(SETTINGS_PATH)
    except Exception:
        return
    s = cp["whisper"] if cp.has_section("whisper") else {}
    for key in SAVED_KEYS:
        if s.get(key):
            setattr(cfg, key, s[key])
    for key in SAVED_FLAGS:
        if s.get(key):
            setattr(cfg, key, s[key] != "no")
    if cfg.engine not in ENGINES:
        cfg.engine = "whisper"
    if cp.has_section("local_models"):
        cfg.local_files = [v for v in cp["local_models"].values() if Path(v).is_file()]
    if cp.has_section("llm"):
        l = cp["llm"]
        for prov, mem in cfg.llm_mem.items():
            mem["endpoint"] = l.get(f"{prov}_endpoint", mem["endpoint"])
            mem["model"] = l.get(f"{prov}_model", mem["model"])
        if l.get("engine") in lt.LLM_ENGINES:
            cfg.llm_engine = l["engine"]
        if l.get("send_per") in SEND_PER:
            cfg.llm_send_per = l["send_per"]
        try:
            cfg.llm_batch = max(1, min(200, int(l.get("batch", 25))))
            cfg.llm_seconds = max(1, min(3600, int(l.get("seconds", 60))))
        except ValueError:
            pass
        cfg.llm_unload = l.get("unload", "yes") != "no"
    if cp.has_section("last_dirs"):
        cfg.last_dirs = {k: v for k, v in cp["last_dirs"].items()
                         if v and Path(v).exists()}


def save_settings(cfg: Cfg):
    if cfg.locked:   # a remote visitor does not change the owner's settings
        return
    # read first so keys written by older versions survive
    cp = configparser.ConfigParser(interpolation=None)
    try:
        cp.read(SETTINGS_PATH)
    except Exception:
        pass
    if not cp.has_section("whisper"):
        cp.add_section("whisper")
    for key in SAVED_KEYS:
        val = getattr(cfg, key)
        cp["whisper"][key] = apikeys.plain_address(val) if key == "srv_endpoint" else val
    for key in SAVED_FLAGS:
        cp["whisper"][key] = "yes" if getattr(cfg, key) else "no"
    # the API key is intentionally not written to disk
    llm = {"engine": cfg.llm_engine, "batch": str(cfg.llm_batch),
           "send_per": cfg.llm_send_per, "seconds": str(cfg.llm_seconds),
           "unload": "yes" if cfg.llm_unload else "no"}
    for prov, mem in cfg.llm_mem.items():
        llm[f"{prov}_endpoint"] = apikeys.plain_address(mem["endpoint"])
        llm[f"{prov}_model"] = mem["model"]
    cp["llm"] = llm
    cp["last_dirs"] = cfg.last_dirs
    cp["local_models"] = {str(i): p for i, p in enumerate(cfg.local_files)}
    try:
        SETTINGS_PATH.parent.mkdir(parents=True, exist_ok=True)
        with open(SETTINGS_PATH, "w") as fh:
            cp.write(fh)
    except Exception:
        pass


# ==========================================================
#  Process worker and log
# ==========================================================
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
class _Bridge:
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


# ==========================================================
#  App
# ==========================================================
SECTIONS = [  # id, label, icon
    ("input", "Input", ft.Icons.INSERT_DRIVE_FILE_OUTLINED),
    ("model", "Model", ft.Icons.MEMORY),
    ("export", "Export", ft.Icons.FOLDER_OPEN_OUTLINED),
    ("adv", "Advanced", ft.Icons.TUNE),
    ("set", "Settings", ft.Icons.SETTINGS_OUTLINED),
]
SUBTITLES = {
    "input": "Choose the audio or video to transcribe",
    "model": "What to run, in which language and on which device",
    "export": "Where the results go and in which format",
    "adv": "Decoding and extra arguments",
    "set": "Whisper location",
}
NARROW = 720  # below this width the sidebar becomes a bottom bar


class App:
    def __init__(self, page: ft.Page, locked: bool = False):
        self.page = page
        self.cfg = Cfg()
        load_settings(self.cfg)
        self.cfg.locked = locked
        self.languages = discover_languages()
        self.models = discover_models()
        self.devices = discover_devices()
        if self.cfg.model not in self.models:
            self.cfg.model = self.models[min(3, len(self.models) - 1)]
        # a saved Intel GPU is checked once the window is up, not dropped now
        if (self.cfg.device not in [d for d, _ in self.devices]
                and not (self.cfg.device.startswith("xpu") and may_have_xpu())):
            self.cfg.device = self.devices[0][0]

        self.section = "input"
        self.side_open = True
        self.dock_open = False
        self.running = False
        self.worker: Optional[ProcessWorker] = None
        self.log = Log()
        self.queue: asyncio.Queue = asyncio.Queue()
        self.loop = asyncio.get_event_loop()
        self.job: dict = {}
        self.llm_worker: Optional[lt.LLMTranslateWorker] = None
        self.llm_key = ""   # kept in memory only
        self.srv_key = ""
        self.pt_source = "local" if self.cfg.model.endswith(".pt") else "official"

        self.fields: dict[str, ft.TextField] = {}
        self.picker = ft.FilePicker()
        self.clipboard = ft.Clipboard()
        page.services.extend([self.picker, self.clipboard])

        self._save_pending = False
        self._build()
        page.run_task(self._probe_accelerators)

    async def _probe_accelerators(self):
        if not may_have_xpu():
            return
        found = await asyncio.to_thread(probe_xpu)
        known = {d for d, _ in self.devices}
        new = [d for d in found if d[0] not in known]
        if new:
            self.devices = self.devices[:-1] + new + self.devices[-1:]
        if self.cfg.device not in [d for d, _ in self.devices]:
            self.cfg.device = self.devices[0][0]
        if new:
            self._show()
            self.page.update()

    # one write shortly after the last change, so typing does not hit the disk per key
    def _touch(self):
        if self._save_pending:
            return
        self._save_pending = True

        async def later():
            await asyncio.sleep(0.5)
            self._save_pending = False
            save_settings(self.cfg)
        self.page.run_task(later)

    # ----- small widgets -----
    def _text_field(self, key: str, label: str, hint: str = "", **kw) -> ft.TextField:
        locked = self.cfg.locked and key in OWNER_ONLY

        def changed(e):
            if locked:
                return
            setattr(self.cfg, key, e.control.value)
            self._refresh_summary()
        f = ft.TextField(value=getattr(self.cfg, key), label=label, hint_text=hint,
                         tooltip=TIPS.get(key), on_change=changed, read_only=locked,
                         **FIELD, **kw)
        self.fields[key] = f
        return f

    def _switch(self, key: str, label: str, hint: str) -> ft.Switch:
        def changed(e):
            setattr(self.cfg, key, e.control.value)
            self._refresh_summary()
        return ft.Switch(label=f"{label}  ({hint})", value=getattr(self.cfg, key),
                         tooltip=TIPS.get(key), on_change=changed, active_color=ACCENT)

    def _card(self, *controls, title: str = "") -> ft.Container:
        col = ft.Column(spacing=GAP, controls=list(controls))
        if title:
            col.controls.insert(0, ft.Text(title.upper(), size=12,
                                           color=MUTED))
        return ft.Container(col, padding=20, border_radius=14, bgcolor=CARD,
                            border=ft.Border.all(1, LINE))

    # layout helpers: every card builds its rows from these, so spacing and
    # alignment come out the same everywhere
    @staticmethod
    def _line(field_: ft.Control, button: Optional[ft.Control] = None) -> ft.Control:
        if button is None:
            return field_
        field_.expand = True
        return ft.Row([field_, button], spacing=GAP,
                      vertical_alignment=ft.CrossAxisAlignment.CENTER)

    @staticmethod
    @staticmethod
    def _grid(cells: list[ft.Control]) -> ft.ResponsiveRow:
        return ft.ResponsiveRow(cells, spacing=GAP, run_spacing=GAP,
                                vertical_alignment=ft.CrossAxisAlignment.START)

    def _path_row(self, key: str, label: str, *, directory=False, media=False,
                  kind="", primary=False) -> ft.Row:
        field_ = self._text_field(key, label)

        async def browse(_):
            await self.pick_path(key, directory=directory, media=media, kind=kind)
        # the main file of the app gets the filled button
        button = (ft.FilledButton("Browse", icon=ft.Icons.FOLDER_OPEN, on_click=browse)
                  if primary else ft.OutlinedButton("Browse", on_click=browse))
        return self._line(field_, button)

    # ----- sections -----
    def _view_input(self):
        self.file_info = ft.Text(size=13, color=MUTED)
        self._refresh_file_info()
        return [self._card(
            ft.Text("Choose an audio or video file", size=16, weight=ft.FontWeight.W_600,
                    color=TEXT),
            ft.Text("mp3, wav, m4a, flac, mp4, mkv, anything ffmpeg can read",
                    size=13, color=MUTED),
            self._path_row("audio", "Input file", media=True, primary=True),
            self.file_info)]

    def _refresh_file_info(self):
        p = Path(self.cfg.audio).expanduser() if self.cfg.audio else None
        if p and p.is_file():
            self.file_info.value = f"{p.name} · {p.stat().st_size / 1e6:.1f} MB"
        else:
            self.file_info.value = "No file chosen" if not p else "File not found"

    def _view_model(self):
        c = self.cfg
        task = ft.SegmentedButton(
            segments=[ft.Segment(value=t, label=t.capitalize()) for t in TASKS],
            selected=[c.task], on_change=self._on_task)
        engine = ft.SegmentedButton(
            segments=[ft.Segment(value=k, label=v) for k, v in ENGINES.items()],
            selected=[c.engine], on_change=self._on_transcriber)
        llm = c.llm_active()
        translating = c.task == "translate"
        # the same control as the language field, so the two are always the same height
        device = self._combo("Device", self.devices, c.device,
                             lambda k: self._set("device", k, vram=True), tip=TIPS["device"])
        # with an LLM the language is the target and sits in the translation card;
        # otherwise it is the spoken one. whisper.cpp and the server pick their own hardware
        row, names = [], []
        if not llm:
            row.append(ft.Container(self._language_combo(), col={"sm": 6, "xs": 12}))
            names.append("Language")
        if c.engine in ("whisper", "faster"):
            row.append(ft.Container(device, col={"sm": 6, "xs": 12}))
            names.append("device")
        self.vram_text = ft.Text(size=13)
        self._refresh_vram()
        self.model_cards: dict[str, ft.Container] = {}
        views = [self._card(task, title="Task")]
        # translating comes first: the model that translates is what the user chose the task for
        if translating:
            views.append(self._translation_card())
        views.append(self._card(engine, ft.Text(ENGINE_NOTES[c.engine], size=13, color=MUTED),
                                title="Transcribe with"))
        if row:
            views.append(self._card(self._grid(row),
                                    title=" and ".join(names).capitalize()))
        views += {"whisper": self._whisper_cards, "faster": self._faster_cards,
                  "cpp": self._cpp_cards, "server": self._server_cards}[c.engine]()
        return views

    def _language_combo(self) -> ft.Column:
        c = self.cfg
        return self._combo("Translate to" if c.llm_active() else "Spoken language",
                           [(k, language_label(k)) for k in self.languages],
                           c.language, lambda k: self._set("language", k))

    def _model_title(self, base: str) -> str:
        return f"{base} (transcribes the audio)" if self.cfg.llm_active() else base

    def _whisper_cards(self) -> list[ft.Control]:
        c = self.cfg
        own = self.pt_source == "local"

        async def pick_dir(_):
            await self.pick_path("model_dir", directory=True)

        def source(e):
            self.pt_source = e.control.selected[0]
            if self.pt_source == "official":
                if c.model.endswith(".pt"):
                    c.model = "medium"
            elif not c.model.endswith(".pt") and (found := scan_local(c.model_dir, c.local_files)):
                c.model = str(found[0])
            self._show()

        grid = self._grid
        pick = ft.SegmentedButton(
            segments=[ft.Segment(value="official", label="Official"),
                      ft.Segment(value="local", label="Local files")],
            selected=[self.pt_source], on_change=source)
        # shown with the local files only; it still applies to the official models too
        folder = self._line(
            self._text_field("model_dir", "Model folder", str(whisper_cache_dir()),
                             on_submit=lambda _: self._show()),
            ft.OutlinedButton("Browse", on_click=pick_dir))
        if own:
            mine = [self._model_card(str(p), p.stem, f"Local · {p.stat().st_size / 1e9:.1f} GB",
                                     tip=str(p)) for p in scan_local(c.model_dir, c.local_files)]
            body = [folder,
                    grid(mine) if mine else ft.Text(
                        "No .pt files found. Add one, or put them in the model folder.",
                        size=13, color=MUTED),
                    ft.OutlinedButton("Add model file", icon=ft.Icons.ADD,
                                      on_click=self.add_local_model)]
        else:
            body = [grid([self._model_card(m, m, f"{model_hint(m)} · ~{model_vram_gb(m)} GB",
                                           downloaded=is_downloaded(m, c.model_dir))
                          for m in self.models])]
        self._style_model_cards()
        return [self._card(pick, *body, self.vram_text,
                           title=self._model_title("Whisper model"))]

    def _faster_cards(self) -> list[ft.Control]:
        c = self.cfg
        if not fw_available():
            return [self._card(ft.Text(
                "faster-whisper is not installed. Install it with:  uv sync --extra faster",
                size=13, color=ft.Colors.AMBER), title="faster-whisper")]
        names = [n for n in FW_SIZES if not fw_models() or n in fw_models()]
        cards = [self._model_card(n, n, f"{model_hint(n)} · ~{model_vram_gb(n)} GB",
                                  downloaded=fw_downloaded(n)) for n in names]
        self._style_model_cards()

        async def pick_dir(_):
            await self.pick_path("fw_model", directory=True)
        compute = ft.Dropdown(
            **FIELD,
            value=c.fw_compute, label="Compute type", menu_height=300,
            tooltip=TIPS["fw_compute"],
            options=[ft.DropdownOption(key=k, text=k) for k in FW_COMPUTE],
            on_select=lambda e: self._set("fw_compute", e.control.value))
        return [self._card(self._grid(cards),
                           self.vram_text, title=self._model_title("faster-whisper model")),
                self._card(
                    self._line(self._text_field("fw_model", "Model name or folder",
                                                "e.g. large-v3, or a CTranslate2 folder"),
                               ft.OutlinedButton("Browse", on_click=pick_dir)),
                    compute, title="Custom model")]

    def _cpp_cards(self) -> list[ft.Control]:
        async def detect(_):
            if p := find_cpp():
                self.cfg.cpp_exe = str(p)
                self.fields["cpp_exe"].value = str(p)
                self._toast(f"Found whisper.cpp at {p}")
            else:
                self._toast("Could not find whisper-cli on PATH. Browse to it instead.")
            self.page.update()
        return [self._card(
            *([] if self.cfg.locked else [
                self._path_row("cpp_exe", "whisper.cpp program (whisper-cli)"),
                ft.OutlinedButton("Auto-detect", on_click=detect)]),
            self._path_row("cpp_model", "Model file (ggml .bin or .gguf)", kind="ggml"),
            ft.Text("The audio is converted to 16 kHz WAV with ffmpeg first.", size=13,
                    color=MUTED), title=self._model_title("whisper.cpp"))]

    def _server_cards(self) -> list[ft.Control]:
        async def fetch(_):
            await self.fetch_server_models()

        return [self._card(
            self._text_field("srv_endpoint", "Server address", "http://localhost:8080/v1"),
            self._line(self._text_field("srv_model", "Model id", "as the server names it"),
                       ft.OutlinedButton("Fetch", on_click=fetch)),
            *self._key_controls("server", "optional, or set WHISPER_GUI_SERVER_KEY"),
            ft.Text("Works with whisper.cpp's server, faster-whisper-server, LocalAI and "
                    "others that offer /v1/audio/transcriptions.", size=13, color=MUTED),
            title=self._model_title("Server"))]

    # the key field, plus the opt-in switch when a system keyring exists
    def _key_controls(self, slot: str, hint: str) -> list[ft.Control]:
        def changed(e):
            setattr(self, "srv_key" if slot == "server" else "llm_key", e.control.value)

        def remember(e):
            self.cfg.remember_key = e.control.value
            self._touch()
            if not e.control.value:
                self.page.run_task(self._forget_keys)
        controls: list[ft.Control] = [ft.TextField(
            value=self.srv_key if slot == "server" else self.llm_key, label="API key",
            hint_text=hint, password=True, can_reveal_password=True, **FIELD,
            on_change=changed)]
        if apikeys.keyring_available() and not self.cfg.locked:
            controls.append(ft.Switch(
                label="Remember in the system keyring", value=self.cfg.remember_key,
                tooltip="Kept by the desktop's keyring, not in the settings file",
                on_change=remember, active_color=ACCENT))
        return controls

    def _endpoint(self, slot: str) -> str:
        c = self.cfg
        if slot == "server":
            return c.srv_endpoint
        return c.llm_mem[c.llm_engine]["endpoint"] or lt.LLM_DEFAULT_ENDPOINT[c.llm_engine]

    async def _key(self, slot: str) -> str:
        if apikeys.has_secret(self._endpoint(slot)):
            self._toast("A password or token in the server address is not saved. "
                        "Use the API key field instead.")
        typed = self.srv_key if slot == "server" else self.llm_key
        key = await asyncio.to_thread(apikeys.resolve, typed, slot, self._endpoint(slot),
                                      self.cfg.remember_key)
        if key and apikeys.sends_in_clear(self._endpoint(slot)):
            self._warn("The API key is sent over plain http to another machine, so "
                       "others on the network could read it. Use an https address if "
                       "the server offers one.")
        return key

    async def _forget_keys(self):
        for slot in ("server", "llm"):
            await asyncio.to_thread(apikeys.delete_stored, slot, self._endpoint(slot))
        self._toast("Removed the saved keys from the keyring")

    async def fetch_server_models(self):
        c = self.cfg
        key = await self._key("server")
        try:
            models = await asyncio.to_thread(
                lt.LLMClient("openai", c.srv_endpoint, "", key).list_models)
        except Exception as e:
            self._toast(f"Could not list models: {e}")
            return
        if not models:
            self._toast("The server returned no models.")
            return
        m = await self._search_dialog("Choose model", [(x, x) for x in models])
        if m:
            c.srv_model = m
            if "srv_model" in self.fields:
                self.fields["srv_model"].value = m
            self._refresh_summary()
            self.page.update()

    async def add_local_model(self, _):
        if self.page.web:
            self._toast("Type the folder as seen from the machine running the app.")
            return
        path = await self._dialog("Choose a Whisper model (.pt)", False,
                                  self._start_dir("model_dir"), MODEL_PT, ["pt"])
        if not path:
            return
        if path not in self.cfg.local_files:
            self.cfg.local_files.append(path)
        self.cfg.model = path
        self.pt_source = "local"
        self._show()

    def _on_transcriber(self, e):
        self.cfg.engine = e.control.selected[0]
        self._show()

    def _translation_card(self) -> ft.Container:
        c, eng = self.cfg, self.cfg.llm_engine
        engine = ft.Dropdown(
            **FIELD,
            value=eng, label="Translate with", menu_height=300,
            options=[ft.DropdownOption(key=k, text=v) for k, v in lt.LLM_ENGINES.items()],
            on_select=self._on_engine)
        if eng == "whisper":
            note = ("Whisper's own translation only goes to English. Pick LM Studio or "
                    "Claude to translate into any language.")
            return self._card(engine, ft.Text(note, size=13, color=MUTED), title="Translation")
        mem = c.llm_mem[eng]

        def number(key, label, lo, hi):
            def changed(e):
                try:
                    setattr(c, key, max(lo, min(hi, int(e.control.value))))
                    self._touch()
                except ValueError:
                    pass
            return ft.TextField(value=str(getattr(c, key)), label=label, **FIELD,
                                tooltip=TIPS.get(key),
                                keyboard_type=ft.KeyboardType.NUMBER, on_change=changed,
                                col={"xs": 6, "sm": 3})

        def remember(key):
            def changed(e):
                if c.locked:
                    return
                mem[key] = e.control.value
                self._touch()
            return changed

        per = ft.SegmentedButton(
            segments=[ft.Segment(value=k, label=v) for k, v in SEND_PER.items()],
            selected=[c.llm_send_per], on_change=self._on_send_per)
        by_time = c.llm_send_per == "time"
        sizing = (number("llm_seconds", "Seconds per request", 1, 3600) if by_time
                  else number("llm_batch", "Lines per request", 1, 200))
        endpoint = ft.TextField(value=mem["endpoint"], label="Endpoint URL", read_only=c.locked, **FIELD,
                                on_change=remember("endpoint"))
        model = ft.TextField(value=mem["model"], label="Model id", **FIELD,
                             on_change=remember("model"))
        self.fields["llm_model"] = model

        async def fetch(_):
            await self.fetch_models()

        key_hint = ("required, or set ANTHROPIC_API_KEY" if eng == "anthropic"
                    else "optional, or set WHISPER_GUI_LLM_KEY")
        controls = [
            engine,
            self._language_combo(),
            ft.Text("Whisper transcribes first, then the model translates the files.",
                    size=13, color=MUTED),
            self._line(per, ft.Container(sizing, width=180)),
            endpoint,
            self._line(model, ft.OutlinedButton("Fetch", on_click=fetch)),
            *self._key_controls("llm", key_hint)]
        # unloading only makes sense for a model running on this machine
        if eng == "openai":
            sw = self._switch("llm_unload", "Unload model afterwards",
                              "frees VRAM on LM Studio or Ollama")
            controls.append(sw)
        return self._card(*controls, title="Translation")

    async def fetch_models(self):
        c = self.cfg
        key = await self._key("llm")
        try:
            models = await asyncio.to_thread(c.client(key).list_models)
        except Exception as e:
            hint = ("Check the API key and endpoint." if c.llm_engine == "anthropic"
                    else "Is LM Studio's server running? (Developer tab > Start Server)")
            self._toast(f"Could not list models: {e}. {hint}")
            return
        if not models:
            self._toast("The server returned no models. Download or load one first.")
            return

        m = await self._search_dialog("Choose model", [(x, x) for x in models])
        if m:
            c.llm_mem[c.llm_engine]["model"] = m
            if "llm_model" in self.fields:
                self.fields["llm_model"].value = m
            self._touch()
            self.page.update()

    # a list with a search box: entries that start with the typed text come first,
    # then the ones that merely contain it; Enter takes the first
    async def _search_dialog(self, title: str, items: list[tuple[str, str]]) -> Optional[str]:
        fut: asyncio.Future = self.loop.create_future()
        shown: list[tuple[str, str]] = []
        results = ft.ListView(height=340, spacing=0)

        def done(key):
            if not fut.done():
                fut.set_result(key)
                self.page.pop_dialog()

        def render(q: str = ""):
            q = q.strip().lower()
            starts = [i for i in items if i[1].lower().startswith(q)]
            rest = [i for i in items if q in i[1].lower() and i not in starts]
            shown[:] = starts + rest
            results.controls = [ft.ListTile(title=ft.Text(t), on_click=lambda _, k=k: done(k))
                                for k, t in shown]

        def typed(e):
            render(e.control.value)
            self.page.update()
        render()
        self.page.show_dialog(ft.AlertDialog(
            modal=True, title=ft.Text(title),
            content=ft.Container(ft.Column([
                ft.TextField(hint_text="Type to search", autofocus=True, **FIELD,
                             prefix_icon=ft.Icons.SEARCH, on_change=typed,
                             on_submit=lambda _: done(shown[0][0]) if shown else None),
                results], tight=True), width=420),
            actions=[ft.TextButton("Cancel", on_click=lambda _: done(None))]))
        return await fut

    # Flet's dropdown cannot filter by what a key starts with, so this is a text
    # field with a list under it: entries starting with the typed text only, or
    # the ones containing it when none start with it
    def _combo(self, label: str, items: list[tuple[str, str]], current: str, on_pick,
               tip: str = "") -> ft.Column:
        names = dict(items)
        state = {"key": current, "hits": items, "gen": 0}
        rows = ft.ListView(spacing=0)
        box = ft.Container(rows, visible=False, border_radius=8, bgcolor=SIDE,
                           border=ft.Border.all(1, LINE))

        def fill(q: str = ""):
            q = q.strip().lower()
            if q:
                hits = ([i for i in items if i[1].lower().startswith(q)]
                        or [i for i in items if q in i[1].lower()])
            else:
                hits = items
            state["hits"] = hits
            rows.controls = [ft.ListTile(title=ft.Text(t), dense=True,
                                         on_click=lambda _, k=k: pick(k))
                             for k, t in hits]
            rows.height = max(48, min(280, 48 * len(hits)))

        def pick(key: str):
            state["key"] = key
            close()
            on_pick(key)

        def close():
            box.visible = False
            tf.value = names.get(state["key"], "")
            self.page.update()

        def show():
            state["gen"] += 1
            fill()
            box.visible = True
            tf.value = ""
            self.page.update()

        def typed(e):
            fill(e.control.value)
            box.visible = True
            self.page.update()

        # clicking outside closes the list, but a beat late: the click on an
        # entry arrives after the field has already lost focus
        def blurred(_):
            gen = state["gen"]

            async def later():
                await asyncio.sleep(0.35)
                if box.visible and state["gen"] == gen:
                    close()
            self.page.run_task(later)

        tf = ft.TextField(
            value=names.get(current, ""), label=label, tooltip=tip or None, **FIELD,
            on_focus=lambda _: show(),
            on_blur=blurred,
            on_change=typed, suffix_icon=ft.Icons.ARROW_DROP_DOWN,
            on_submit=lambda _: pick(state["hits"][0][0]) if state["hits"] else None)
        return ft.Column([tf, box], spacing=4)

    def _on_engine(self, e):
        self.cfg.llm_engine = e.control.value
        self._touch()
        self._show()

    def _on_send_per(self, e):
        self.cfg.llm_send_per = e.control.selected[0]
        self._touch()
        self._show()

    def _model_card(self, key: str, title: str, sub: str, downloaded=None, tip="") -> ft.Container:
        # fixed height and one-line texts keep the grid even
        head = [ft.Text(title, size=14, weight=ft.FontWeight.W_600, no_wrap=True,
                        overflow=ft.TextOverflow.ELLIPSIS, expand=True)]
        if downloaded is not None:
            head.append(ft.Icon(
                ft.Icons.CHECK if downloaded else ft.Icons.CLOUD_DOWNLOAD_OUTLINED,
                size=16, color=ACCENT if downloaded else MUTED,
                tooltip="Downloaded" if downloaded else "Downloads on first use"))
        card = ft.Container(
            ft.Column([ft.Row(head, spacing=6),
                       ft.Text(sub, size=12, color=MUTED, no_wrap=True,
                               overflow=ft.TextOverflow.ELLIPSIS)], spacing=2,
                      alignment=ft.MainAxisAlignment.CENTER),
            height=64, padding=ft.Padding(left=14, right=14, top=0, bottom=0),
            border_radius=10, ink=True, col={"xs": 6, "md": 4}, tooltip=tip or sub,
            on_click=lambda _: self._pick_model(key))
        self.model_cards[key] = card
        return card

    def _model_attr(self) -> str:
        return "fw_model" if self.cfg.engine == "faster" else "model"

    def _style_model_cards(self):
        cur = getattr(self.cfg, self._model_attr())
        for m, c in self.model_cards.items():
            on = m == cur
            c.bgcolor = "#1d2b27" if on else SIDE
            c.border = ft.Border.all(1, ACCENT if on else "#2f3540")

    def _pick_model(self, m: str):
        setattr(self.cfg, self._model_attr(), m)
        if "fw_model" in self.fields:
            self.fields["fw_model"].value = m
        self._style_model_cards()
        self._refresh_vram()
        self._refresh_summary()
        self.page.update()

    def _view_export(self):
        fmts = ft.SegmentedButton(
            segments=[ft.Segment(value=f, label=f".{f}" if f != "all" else "All")
                      for f in OUTPUT_FORMATS],
            selected=[self.cfg.format],
            on_change=lambda e: self._set("format", e.control.selected[0]))
        return [self._card(self._path_row("outdir", "Output folder", directory=True),
                           ft.Text("Leave blank to save next to the input file.", size=12,
                                   color=MUTED),
                           self._text_field("outname", "File name (optional)",
                                            "Same as the input file"),
                           title="Destination"),
                self._card(fmts, self._switch(
                               "drop_wordless", "Remove ***",
                               "drop lines without words, such as *** or ♪♪, from the output"),
                           ft.Text(
                    "Files with the same name in the output folder are overwritten.",
                    size=13, color=ft.Colors.AMBER), title="Format")]

    # "NVIDIA GeForce RTX 4070 (cuda:0)" becomes "NVIDIA GeForce RTX 4070"
    def _device_name(self) -> str:
        label = dict(self.devices).get(self.cfg.device, self.cfg.device)
        return label.rsplit(" (", 1)[0]

    # shows only what the chosen engine and device make use of
    def _view_adv(self):
        c = self.cfg
        eng, gpu = c.engine, not c.device.startswith("cpu")
        decoding = {"whisper": ["temperature", "beam_size", "best_of", "patience"],
                    "faster": ["temperature", "beam_size", "best_of", "patience"],
                    "server": ["temperature"], "cpp": []}[eng]
        labels = {"temperature": "Temperature", "beam_size": "Beam size",
                  "best_of": "Best of", "patience": "Patience"}

        def cell(key, label, hint="", **col):
            return ft.Container(self._text_field(key, label, hint), col=col or {"xs": 12})
        views = []
        if decoding:
            views.append(self._card(
                self._grid([cell(k, labels[k], sm=3, xs=6) for k in decoding]),
                title="Decoding"))
        switches = []
        if eng != "server":
            switches.append(self._switch("word_ts", "Word-level timestamps", "slower"))
        if eng in ("whisper", "faster"):
            switches.append(self._switch("cond_prev", "Condition on previous text",
                                         "keeps context"))
        if eng == "whisper":
            if gpu:
                switches.append(self._switch("fp16", "Half precision", "faster on a GPU"))
            switches.append(self._switch("verbose", "Verbose output", "print segments live"))
        if switches:
            views.append(self._card(*switches, title="Behaviour"))
        # the prompt reaches every engine; threads only matter on a CPU, and
        # extra arguments only exist for the whisper command
        more = [self._grid([cell("prompt", "Initial prompt",
                                 "Names and terms to bias the transcript", xs=12)])]
        row = []
        if eng == "cpp" or (eng == "whisper" and not gpu):
            row.append(cell("threads", "CPU threads", sm=4, xs=12))
        if eng == "whisper" and not c.locked:
            row.append(cell("extra", "Extra CLI arguments", sm=8 if row else 12, xs=12))
        if row:
            more.append(self._grid(row))
        views.append(self._card(*more, title="More"))
        views.append(ft.Text(
            f"Showing the options {ENGINES[eng]} uses on {self._device_name()}.",
            size=12, color=MUTED))
        return views

    def _view_set(self):
        async def detect(_):
            if p := find_whisper():
                self.cfg.exe = str(p)
                self.fields["exe"].value = str(p)
                self._toast(f"Found whisper at {p}")
            else:
                self._toast("Could not find 'whisper' in a local venv or on PATH.")
            self.page.update()
        dialog = ft.SegmentedButton(
            segments=[ft.Segment(value="builtin", label="Built-in"),
                      ft.Segment(value="native", label="System")],
            selected=[self.cfg.file_dialog],
            on_change=lambda e: self._set("file_dialog", e.control.selected[0]))
        program = [] if self.cfg.locked else [self._card(
            self._path_row("exe", "Whisper executable"),
            ft.OutlinedButton("Auto-detect", on_click=detect), title="Whisper")]
        return [*program,
                self._card(dialog, ft.Text(
                    "Built-in looks the same everywhere. System uses the desktop's own "
                    "dialog and falls back to the built-in one if that fails.",
                    size=13, color=MUTED), title="File dialogs")]

    # ----- layout -----
    def _build(self):
        page = self.page
        page.title = "Whisper GUI"
        page.theme_mode = ft.ThemeMode.DARK
        page.theme = ft.Theme(color_scheme_seed=ACCENT)
        page.dark_theme = ft.Theme(color_scheme_seed=ACCENT)
        page.padding = 0
        page.bgcolor = BG
        page.on_resize = self._on_resize
        page.on_close = lambda _: self._shutdown()

        self.side = ft.Container(bgcolor=SIDE, padding=12,
                                 border=ft.Border(right=ft.BorderSide(1, LINE)))
        self.bar = ft.NavigationBar(
            destinations=[], visible=False, bgcolor=SIDE,
            on_change=lambda e: self._go(self._visible_sections()[e.control.selected_index][0]))

        self.title = ft.Text(size=20, weight=ft.FontWeight.W_600)
        self.subtitle = ft.Text(size=13, color=MUTED)
        self.mode = ft.SegmentedButton(
            segments=[ft.Segment(value="simple", label="Simple"),
                      ft.Segment(value="adv", label="Advanced")],
            selected=["adv" if self.cfg.adv else "simple"], on_change=self._on_mode)
        header = ft.Container(
            ft.Row([ft.Column([self.title, self.subtitle], spacing=2, expand=True),
                    self.mode], vertical_alignment=ft.CrossAxisAlignment.CENTER),
            padding=ft.Padding(left=24, right=24, top=12, bottom=12))

        # stretch, so every card spans the full width instead of hugging its content
        self.body = ft.Column(spacing=16, scroll=ft.ScrollMode.AUTO, expand=True,
                              horizontal_alignment=ft.CrossAxisAlignment.STRETCH)
        self.log_view = ft.Text("", font_family="monospace", size=12.5, selectable=True)
        self.log_box = ft.Container(
            ft.Column([
                ft.Row([ft.Text("OUTPUT", size=12, color=MUTED, expand=True),
                        ft.TextButton("Copy", on_click=self.copy_log),
                        ft.TextButton("Clear", on_click=self.clear_log)], spacing=0),
                ft.Column([self.log_view], scroll=ft.ScrollMode.AUTO, auto_scroll=True,
                          expand=True)], spacing=0),
            height=260, padding=12, visible=False, border_radius=10,
            bgcolor=BG,
            margin=ft.Margin(left=24, right=24, top=12, bottom=0))
        self.dock_btn = ft.OutlinedButton("Output", icon=ft.Icons.KEYBOARD_ARROW_UP,
                                          on_click=self._toggle_dock)
        self.summary = ft.Text(size=13, no_wrap=True, overflow=ft.TextOverflow.ELLIPSIS)
        self.progress = ft.ProgressBar(value=0, bar_height=4, color=ACCENT, visible=False)
        self.pct = ft.Text(size=13, width=44, text_align=ft.TextAlign.RIGHT)
        self.run_btn = ft.FilledButton("Execute", icon=ft.Icons.PLAY_ARROW,
                                       on_click=self.on_execute)
        self.stop_btn = ft.OutlinedButton("Stop", icon=ft.Icons.STOP, visible=False,
                                          on_click=self.on_stop)
        dock = ft.Container(
            ft.Column([self.log_box,
                       ft.Container(ft.Row([
                           self.dock_btn,
                           ft.Column([self.summary, self.progress], spacing=6, expand=True),
                           self.pct, self.run_btn, self.stop_btn],
                           vertical_alignment=ft.CrossAxisAlignment.CENTER),
                           padding=ft.Padding(left=24, right=24, top=10, bottom=10))],
                      spacing=0),
            bgcolor=SIDE, border=ft.Border(top=ft.BorderSide(1, LINE)))

        main = ft.Column([header, ft.Container(self.body, expand=True,
                                               padding=ft.Padding(left=24, right=24, top=8, bottom=16)),
                          dock, self.bar], spacing=0, expand=True)
        # the rail and bar refuse to be added without destinations
        self._rebuild_nav()
        page.add(ft.Row([self.side, main], expand=True, spacing=0))
        self._show()
        self._on_resize(None)
        page.run_task(self._drain)

    def _visible_sections(self):
        return [s for s in SECTIONS if s[0] != "adv" or self.cfg.adv]

    def _side_item(self, label, icon, on_click, selected=False, strong=False):
        # the icon keeps its x when the sidebar collapses to the icon rail
        row = [ft.Icon(icon, size=20, color=ACCENT if selected else MUTED)]
        if self.side_open:
            row.append(ft.Text(label, size=15 if strong else 14, no_wrap=True,
                               weight=ft.FontWeight.W_600 if strong else None,
                               color=TEXT if selected or strong else MUTED))
        return ft.Container(
            ft.Row(row, spacing=14, vertical_alignment=ft.CrossAxisAlignment.CENTER),
            height=44, padding=ft.Padding(left=12, right=12, top=0, bottom=0),
            alignment=ft.Alignment(-1, 0), border_radius=10, ink=True, tooltip=label,
            bgcolor=SELECTED if selected else None, on_click=on_click)

    def _render_side(self):
        items = [self._side_item("Whisper GUI", ft.Icons.MENU, self._toggle_side,
                                 strong=True),
                 ft.Container(height=8)]
        # Settings is pinned to the bottom, apart from the working sections
        for sid, label, icon in self._visible_sections():
            if sid != "set":
                items.append(self._side_item(label, icon, lambda _, sid=sid: self._go(sid),
                                             selected=sid == self.section))
        items.append(ft.Container(expand=True))
        items.append(self._side_item("Settings", ft.Icons.SETTINGS_OUTLINED,
                                     lambda _: self._go("set"),
                                     selected=self.section == "set"))
        self.side.content = ft.Column(items, spacing=4)
        self.side.width = 236 if self.side_open else 68

    def _rebuild_nav(self):
        secs = self._visible_sections()
        self.bar.destinations = [ft.NavigationBarDestination(icon=i, label=l)
                                 for _, l, i in secs]
        self.bar.selected_index = [s[0] for s in secs].index(self.section)
        self._render_side()

    def _show(self):
        views = {"input": self._view_input, "model": self._view_model,
                 "export": self._view_export, "adv": self._view_adv,
                 "set": self._view_set}
        self.title.value = next(l for i, l, _ in SECTIONS if i == self.section)
        self.subtitle.value = SUBTITLES[self.section]
        self.fields.clear()
        self.body.controls = views[self.section]()
        self._refresh_summary()
        self.page.update()

    # ----- events -----
    def _go(self, sid: str):
        self.section = sid
        save_settings(self.cfg)
        self._rebuild_nav()
        self._show()

    def _toggle_side(self, _):
        self.side_open = not self.side_open
        self._render_side()
        self.page.update()

    def _toggle_dock(self, _=None, force: Optional[bool] = None):
        self.dock_open = (not self.dock_open) if force is None else force
        self.log_box.visible = self.dock_open
        self.dock_btn.icon = (ft.Icons.KEYBOARD_ARROW_DOWN if self.dock_open
                              else ft.Icons.KEYBOARD_ARROW_UP)
        self.page.update()

    def _on_mode(self, e):
        self.cfg.adv = e.control.selected[0] == "adv"
        self._touch()
        if not self.cfg.adv and self.section == "adv":
            self.section = "model"
        self._rebuild_nav()
        self._show()

    def _on_task(self, e):
        self.cfg.task = e.control.selected[0]
        self._show()

    def _on_resize(self, _):
        narrow = (self.page.width or 1000) < NARROW
        self.side.visible = not narrow
        self.bar.visible = narrow
        self.page.update()

    def _set(self, key: str, value, vram: bool = False):
        setattr(self.cfg, key, value)
        if vram:
            self._refresh_vram()
        self._refresh_summary()
        self.page.update()

    def _refresh_summary(self):
        self._touch()
        if self.running:
            return
        c = self.cfg
        name = Path(c.audio).name if c.audio else "no input file"
        self.summary.value = f"{name} · {c.model_name()} · {c.task} · {c.engine} · .{c.format}"
        if self.section == "input":
            self._refresh_file_info()

    def _refresh_vram(self):
        dev = self.cfg.device
        req = self.cfg.vram_need()
        vram = device_vram(dev)
        # in the local list, with nothing picked, there is no model to judge yet
        waiting = (self.cfg.engine == "whisper" and self.pt_source == "local"
                   and not self.cfg.model.endswith(".pt"))
        self.vram_text.visible = not waiting
        if self.cfg.engine not in ("whisper", "faster"):
            text, color = "", MUTED
        elif not dev.startswith("cuda"):
            text, color = "No VRAM limit (CPU/MPS/XPU)", ACCENT
        elif vram is None:
            text, color = "VRAM check unavailable", ft.Colors.AMBER
        elif vram >= req:
            text, color = f"Sufficient · {vram:.1f} GB", ACCENT
        elif req - vram <= 1:
            text, color = f"Borderline · {vram:.1f}/{req} GB", ft.Colors.AMBER
        else:
            text, color = f"Insufficient · {vram:.1f}/{req} GB", ft.Colors.RED_300
        self.vram_text.value, self.vram_text.color = text, color

    # a warning stays until closed; the app keeps working
    def _warn(self, msg: str):
        self.page.show_dialog(ft.SnackBar(ft.Text(msg), duration=60000, show_close_icon=True,
                                          bgcolor="#5a3d00"))

    def _toast(self, msg: str):
        self.page.show_dialog(ft.SnackBar(ft.Text(msg), duration=5000))

    async def _confirm(self, title: str, message: str) -> bool:
        fut: asyncio.Future = self.loop.create_future()
        def answer(v):
            if not fut.done():
                fut.set_result(v)
            self.page.pop_dialog()
        self.page.show_dialog(ft.AlertDialog(
            modal=True, title=ft.Text(title), content=ft.Text(message),
            actions=[ft.TextButton("Cancel", on_click=lambda _: answer(False)),
                     ft.FilledButton("Continue", on_click=lambda _: answer(True))]))
        return await fut

    # ----- file picking -----
    def _start_dir(self, key: str) -> Optional[str]:
        cur = getattr(self.cfg, key, "")
        if cur:
            p = Path(cur).expanduser()
            for cand in (p, p.parent):
                if cand.is_dir():
                    return str(cand)
        last = self.cfg.last_dirs.get(key)
        return last if last and Path(last).exists() else None

    async def _dialog(self, title, directory, start, filters, exts):
        if self.cfg.file_dialog == "native":
            try:
                # the portal first: it is the desktop's own dialog on Linux
                return await fileportal.pick(title, directory=directory, start=start,
                                             filters=filters)
            except fileportal.Unavailable:
                pass
            try:
                if directory:
                    return await self.picker.get_directory_path(
                        dialog_title=title, initial_directory=start)
                files = await self.picker.pick_files(
                    dialog_title=title, initial_directory=start,
                    file_type=ft.FilePickerFileType.CUSTOM if exts else ft.FilePickerFileType.ANY,
                    allowed_extensions=exts)
                return files[0].path if files else None
            except Exception as e:
                # Flet's picker uses the same portal, so on a desktop without a
                # FileChooser both fail; the built-in browser still works
                print(f"File dialog failed: {e}", file=sys.stderr)
                self._warn("The system file dialog is not available, so the built-in "
                           "browser was used instead.")
        return await filebrowser.pick(self.page, title, directory=directory,
                                      start=start, exts=exts)

    async def pick_path(self, key: str, *, directory=False, media=False, kind=""):
        # a browser can't hand the server a real path, so web mode stays typed
        if self.page.web:
            self._toast("Type the path as seen from the machine running the app.")
            return
        path = await self._dialog("Choose a folder" if directory else "Choose a file",
                                  directory, self._start_dir(key),
                                  MEDIA_FILTER if media else MODEL_GGML if kind == "ggml" else None,
                                  MEDIA_EXTS if media else ["bin", "gguf"] if kind == "ggml" else None)
        if not path:
            return
        setattr(self.cfg, key, path)
        self.cfg.last_dirs[key] = path if directory else str(Path(path).parent)
        if key in self.fields:
            self.fields[key].value = path
        if key == "model_dir":
            self._show()
            return
        self._refresh_summary()
        self.page.update()

    # ----- running -----
    def _engine_problem(self) -> Optional[str]:
        c = self.cfg
        if c.engine == "whisper":
            exe = c.whisper_program()
            if not (shutil.which(exe) or Path(exe).exists()):
                return "Whisper was not found. Set it under Settings."
            if self.pt_source == "local" and not c.model.endswith(".pt"):
                return "Pick a local model file, or switch to Official."
            if c.model.endswith(".pt") and not Path(c.model).is_file():
                return f"Model file not found: {c.model}"
        elif c.engine == "faster":
            if not fw_available():
                return "faster-whisper is not installed. Run: uv sync --extra faster"
            if not c.fw_model.strip():
                return "Choose a faster-whisper model."
        elif c.engine == "cpp":
            exe = c.cpp_program()
            if not (shutil.which(exe) or Path(exe).exists()):
                return "whisper.cpp was not found. Set its program under Model."
            if not Path(c.cpp_model).is_file():
                return "Choose the whisper.cpp model file (ggml .bin or .gguf)."
            if not shutil.which("ffmpeg"):
                return "ffmpeg is needed to prepare the audio for whisper.cpp."
        elif not c.srv_endpoint.strip():
            return "Enter the server address."
        return None

    async def on_execute(self, _):
        c = self.cfg
        argv = c.command()
        if not argv:
            self._toast("Choose an input file first.")
            return
        audio = Path(c.audio).expanduser()
        if not audio.exists():
            self._toast(f"Input file not found: {audio}")
            return
        if problem := self._engine_problem():
            self._toast(problem)
            return
        if c.llm_active():
            if c.language == "auto":
                self._toast("Choose the language to translate to.")
                return
            if not c.llm_mem[c.llm_engine]["model"].strip():
                self._toast("Enter a model id in the Translation card, or use Fetch.")
                return
            llm_key = await self._key("llm")
            if c.llm_engine == "anthropic" and not llm_key:
                self._toast("Claude needs an API key: paste it in the Translation card "
                            "or set ANTHROPIC_API_KEY before starting the app.")
                return
        srv_key = await self._key("server") if c.engine == "server" else ""
        outdir = c.outdir_path()
        try:
            outdir.mkdir(parents=True, exist_ok=True)
        except OSError as e:
            self._toast(f"Cannot create the output folder: {e}")
            return
        base = self._clean_name(c.outname.strip()) or audio.stem
        clash = [outdir / f"{base}.{f}" for f in c.formats()
                 if (outdir / f"{base}.{f}").exists()]
        if clash and not await self._confirm(
                "Overwrite?", "These files already exist and will be replaced:\n"
                + "\n".join(p.name for p in clash)):
            return
        req, vram = c.vram_need(), device_vram(c.device)
        if (c.engine in ("whisper", "faster") and vram is not None and vram < req
                and not await self._confirm(
                    "Not enough VRAM",
                    f"{c.model_name()} needs about {req} GB but {c.device} has "
                    f"{vram:.1f} GB. Run anyway?")):
            return
        save_settings(c)
        # everything the steps after Whisper need, so editing the form
        # while it runs cannot change them
        self.job = {"outdir": outdir, "base": base, "formats": c.formats(),
                    "custom": base != audio.stem, "audio": audio,
                    "drop_wordless": c.drop_wordless, "llm": c.llm_active(),
                    "extra": c.extra}
        if self.job["llm"]:
            code, name = c.target()
            self.job.update(
                client=c.client(llm_key), target_code=code, target_name=name,
                batch=c.llm_batch, seconds=c.llm_seconds if c.llm_send_per == "time" else 0,
                unload=c.llm_engine == "openai" and c.llm_unload)
        # line-buffered output so progress shows up as it happens
        if c.engine == "whisper" and (stdbuf := shutil.which("stdbuf")):
            argv = [stdbuf, "-oL", "-eL"] + argv
        self.log.reset(c.drop_wordless)
        self.log_view.value = ""
        self._set_running(True)
        self._toggle_dock(force=True)
        # the key travels in the environment, not on the command line
        env = {"WGUI_API_KEY": srv_key} if c.engine == "server" else {}
        self.worker = ProcessWorker(argv, self._emit, env)
        self.worker.start()

    # worker threads hand their output over to the event loop
    def _emit(self, kind, payload=None):
        if payload is None and isinstance(kind, tuple):
            kind, payload = kind
        self.loop.call_soon_threadsafe(self.queue.put_nowait, (kind, payload))

    def on_stop(self, _):
        if self.worker:
            self.worker.stop()
            self.log.feed("\n[Process termination requested]\n")
        elif self.llm_worker:
            self.llm_worker.stop()
            self.log.feed("\n[LLM] Stop requested; " + (
                "unloading the model...\n" if self.llm_worker.unload_when_done
                else "finishing the current request...\n"))
        else:
            return
        self.stop_btn.disabled = True
        self.page.update()

    def _set_running(self, on: bool):
        self.running = on
        self.run_btn.visible = not on
        self.stop_btn.visible = on
        self.stop_btn.disabled = False
        self.progress.value = None if on else 0
        self.progress.visible = on
        self.pct.value = ""
        if on:
            self.summary.value = f"Transcribing {Path(self.cfg.audio).name}"
        else:
            self._refresh_summary()
        self.page.update()

    # one consumer so UI updates stay on the event loop and are batched
    async def _drain(self):
        while True:
            items = [await self.queue.get()]
            while not self.queue.empty():
                items.append(self.queue.get_nowait())
            ended = []
            for kind, payload in items:
                if kind == "text":
                    self.log.feed(payload)
                else:
                    ended.append((kind, payload))
            self.log_view.value = self.log.text()
            if self.running and self.llm_worker is None and self.log.pct is not None:
                self.progress.value = self.log.pct / 100
                self.pct.value = f"{self.log.pct}%"
            for kind, payload in ended:
                (self._finished if kind == "done" else self._llm_finished)(payload)
            self.page.update()

    def _finished(self, code: int):
        self.log.feed(f"\n[Process finished with exit code {code}]\n")
        self.worker = None
        if code != 0:
            self._set_running(False)
            self._toast(f"Process failed (exit code {code}). See the output.")
            self.log_view.value = self.log.text()
            return
        if self.job["custom"]:
            self._rename_outputs()
        if self.job["drop_wordless"]:
            self._remove_wordless()
        self.log_view.value = self.log.text()
        if self.job["llm"]:
            self._start_llm()   # stays in the running state
            return
        self._set_running(False)
        self._toast_done("Transcription finished")

    def _toast_done(self, msg: str):
        if self.log.warnings:
            msg += f" ({len(self.log.warnings)} warning line(s) hidden from the log)"
        self._toast(msg)

    def _remove_wordless(self):
        job, done = self.job, []
        for fmt in job["formats"]:
            path = job["outdir"] / f"{job['base']}.{fmt}"
            if not path.exists():
                continue
            try:
                n = lt.remove_wordless(path)
            except Exception as e:
                self.log.feed(f"[Cleanup] Could not clean {path.name}: {e}\n")
                continue
            if n:
                done.append(f"{n} from {path.name}")
        if done:
            self.log.feed(f"[Cleanup] Removed lines without words (***, ...): "
                          f"{', '.join(done)}\n")

    # the target language is the Language field, so the spoken one is what
    # Whisper detected, or a --language in the extra arguments
    def _source_language(self) -> Optional[str]:
        if m := re.search(r"--language[=\s]+(\S+)", self.job["extra"]):
            code = m.group(1).lower()
            return whisper_info.languages().get(code, code).title()
        for ln in self.log.clean:
            if m := re.search(r"Detected language:\s*(.+)", ln):
                return m.group(1).strip()
        return None

    def _start_llm(self):
        job = self.job
        files = [job["outdir"] / f"{job['base']}.{f}" for f in job["formats"]]
        files = [f for f in files if f.exists()]
        if not files:
            self._set_running(False)
            self._toast(f"Nothing to translate: no output files in {job['outdir']}")
            return
        source = self._source_language()
        if source and source.strip().lower() == job["target_name"].lower():
            self.log.feed(f"[LLM] The audio is already in {job['target_name']}; "
                          "nothing to translate.\n")
            self.log_view.value = self.log.text()
            self._set_running(False)
            self._toast_done(f"Whisper detected {source}, the same as the target, "
                             "so no translation was needed")
            return
        self.llm_worker = lt.LLMTranslateWorker(
            job["client"], files, job["target_name"], job["target_code"], source,
            job["batch"], _Bridge(self._emit), unload=job["unload"],
            seconds=job["seconds"], log_timeline=lt.timeline_from_log(self.log.clean))
        self.summary.value = f"Translating to {job['target_name']}"
        self.progress.value = None
        self.pct.value = ""
        self.llm_worker.start()

    def _llm_finished(self, payload):
        ok, info = payload
        self.llm_worker = None
        self._set_running(False)
        if not ok:
            self.log.feed(f"[LLM] {info}\n")
            self.log_view.value = self.log.text()
            self._toast(f"Translation failed: {info}. The original files were kept.")
            return
        written, failed = info
        self.log.feed(f"[LLM] Wrote: {', '.join(p.name for p in written)}\n")
        self.log_view.value = self.log.text()
        msg = "Transcription and translation finished"
        if failed:
            msg += f" ({failed} segment(s) could not be translated and were left as-is)"
        self._toast_done(msg)

    def clear_log(self, _=None):
        self.log.reset(self.job.get("drop_wordless", False))
        self.log_view.value = ""
        self.page.update()

    async def copy_log(self, _):
        hide = self.job.get("drop_wordless", False)
        clean = [ln for ln in self.log.clean
                 if not ln.startswith(("[Process finished with exit code",
                                       "[Renamed output files", "[LLM]", "[Cleanup]"))
                 and not (hide and (m := STAMPED.match(ln))
                          and not lt._needs_translation(m.group(1)))]
        await self.clipboard.set("\n".join(clean))
        self._toast("Transcript copied (warnings excluded)")

    @staticmethod
    def _clean_name(name: str) -> str:
        for ext in STRIP_EXTS:
            if name.lower().endswith(f".{ext}"):
                return App._clean_name(name[:-len(ext) - 1])
        return name

    def _rename_outputs(self):
        job = self.job
        for fmt in job["formats"]:
            src = job["outdir"] / f"{job['audio'].stem}.{fmt}"
            dst = job["outdir"] / f"{job['base']}.{fmt}"
            if src.exists() and src != dst:
                try:
                    dst.unlink(missing_ok=True)
                    src.rename(dst)
                except OSError as e:
                    self.log.feed(f"[WARNING: failed to rename {src.name}: {e}]\n")

    def _shutdown(self):
        save_settings(self.cfg)
        if self.worker:
            self.worker.stop()
        if self.llm_worker:
            self.llm_worker.stop()


LOOPBACK = {"127.0.0.1", "::1", "localhost"}


# for a page that other machines can reach: nothing is shown until the access
# token printed in the terminal is entered
def lock_screen(page: ft.Page, token: str, on_ok):
    page.theme_mode = ft.ThemeMode.DARK
    page.bgcolor = BG
    box = ft.TextField(label="Access token", password=True, can_reveal_password=True,
                       autofocus=True, width=360)
    msg = ft.Text("", color=ft.Colors.RED_300)

    async def check(_):
        if secrets.compare_digest(box.value.strip().encode(), token.encode()):
            page.controls.clear()
            page.update()
            on_ok()
        else:
            msg.value = "Wrong token"
            box.value = ""
            page.update()
    box.on_submit = check
    page.add(ft.Container(ft.Column(
        [ft.Text("Whisper GUI", size=20, weight=ft.FontWeight.W_600),
         ft.Text("Enter the access token shown in the terminal.", color=MUTED),
         box, ft.FilledButton("Open", on_click=check), msg], spacing=GAP),
        padding=40))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--web", action="store_true",
                    help="serve in a browser instead of opening a window")
    # bound to this machine unless asked
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8550)
    args = ap.parse_args()
    remote = args.web and args.host not in LOOPBACK
    token = os.environ.get("WHISPER_GUI_TOKEN") or secrets.token_urlsafe(16)

    async def start(page: ft.Page):
        if remote:
            lock_screen(page, token, lambda: App(page, locked=True))
        else:
            App(page)

    if args.web:
        if remote:
            print(f"Access token: {token}\n"
                  "The page is served over plain HTTP: only use it on a network you trust.\n"
                  "Choosing programs and extra arguments is turned off for remote visitors.",
                  file=sys.stderr)
        ft.run(start, view=ft.AppView.WEB_BROWSER, host=args.host, port=args.port)
    else:
        ft.run(start)


if __name__ == "__main__":
    main()
