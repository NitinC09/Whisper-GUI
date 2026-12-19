# What the machine and the installed Whisper offer: languages, models, devices,
# programs. No UI, and nothing here may import torch (1.7 s); see probe_xpu.
from __future__ import annotations

import functools
import importlib.metadata
import importlib.util
import json
import os
import platform
import re
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Optional

from whisper_ui import whisper_info

_FALLBACK_LANGS = ["en", "es", "fr", "de", "it", "nl", "pt",
                   "ru", "zh", "ja", "ko", "ar", "hi"]
_FALLBACK_MODELS = ["tiny", "base", "small", "medium", "large", "turbo"]
_VRAM_BY_KEYWORD = {"tiny": 1, "base": 1, "small": 2,
                    "medium": 5, "large": 10, "turbo": 6}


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
