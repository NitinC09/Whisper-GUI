#!/usr/bin/env python3

from __future__ import annotations

import os
import re
import copy
import json
import queue
import shlex
import shutil
import socket
import threading
import subprocess
import traceback
import importlib.util
import platform
import configparser
import urllib.request
import urllib.error
from pathlib import Path
from typing import Callable, List, Optional, Tuple

import dearpygui.dearpygui as dpg
import whisper
from whisper.tokenizer import LANGUAGES

try:
    import torch
except Exception:
    torch = None

try:
    if os.environ.get("WHISPER_GUI_ENABLE_XPU") == "1":
        import intel_extension_for_pytorch
    else:
        raise ImportError("XPU support disabled by default; "
                           "set WHISPER_GUI_ENABLE_XPU=1 to enable")
except Exception:
    if torch is not None:
        torch.xpu = None

try:
    import pty
    import select
    HAVE_PTY = True
except Exception:
    HAVE_PTY = False

# =========================================================
#  palettes (RGBA tuples for DPG)
# =========================================================
PALETTES = {
    "light": dict(
        bg=(236, 236, 238), card=(252, 252, 253), card_inner=(245, 245, 247),
        border=(213, 213, 218), field=(255, 255, 255), field_border=(199, 199, 204),
        text=(28, 28, 30), muted=(120, 120, 128),
        accent=(0, 115, 255), accent_hover=(0, 165, 255), accent_active=(0, 105, 224),
        danger=(255, 59, 48), danger_hover=(255, 86, 76), danger_active=(224, 48, 38),
        exec=(220, 53, 47), exec_hover=(232, 72, 66), exec_active=(196, 42, 37),
        stop=(120, 120, 128), stop_hover=(138, 138, 146), stop_active=(104, 104, 112),
        ok=(40, 167, 69), warn=(200, 120, 0), bad=(215, 50, 40),
        log_bg=(255, 255, 255), scrollbar=(199, 199, 204), title=(28, 28, 30),
    ),
    "dark": dict(
        bg=(30, 30, 32), card=(44, 44, 46), card_inner=(38, 38, 40),
        border=(64, 64, 68), field=(54, 54, 58), field_border=(74, 74, 80),
        text=(245, 245, 247), muted=(152, 152, 158),
        accent=(10, 122, 255), accent_hover=(40, 165, 255), accent_active=(0, 110, 230),
        danger=(255, 69, 58), danger_hover=(255, 99, 90), danger_active=(220, 50, 42),
        exec=(235, 64, 58), exec_hover=(245, 90, 84), exec_active=(210, 50, 44),
        stop=(99, 99, 105), stop_hover=(120, 120, 126), stop_active=(86, 86, 92),
        ok=(48, 209, 88), warn=(255, 159, 10), bad=(255, 69, 58),
        log_bg=(38, 38, 40), scrollbar=(90, 90, 96), title=(245, 245, 247),
    ),
}

# Font sizes - headers are now larger
FONT_SIZE_BASE = 14
FONT_SIZE_TITLE = 20  # Increased for headers
FONT_SIZE_HEADER = 18  # For section headers
FONT_SIZE_MONO = 13


# ==========================================================
#  Dynamic Whisper / hardware discovery
# ==========================================================
_FALLBACK_LANGS = ["en", "es", "fr", "de", "it", "nl", "pt",
                   "ru", "zh", "ja", "ko", "ar", "hi"]
_FALLBACK_MODELS = ["tiny", "base", "small", "medium", "large", "turbo"]
_VRAM_BY_KEYWORD = {"tiny": 1, "base": 1, "small": 2,
                    "medium": 5, "large": 10, "turbo": 6}


def _nvidia_smi_gpus() -> list[tuple[int, str, float]]:
    """Query GPU index/name/total-VRAM(GB) via nvidia-smi in a throwaway
    subprocess. Deliberately avoids importing/touching torch.cuda in this
    (the GUI's own) process, since doing so creates a CUDA context that
    permanently reserves GPU memory for as long as the GUI runs -- memory
    that then isn't available to the whisper subprocess we later launch."""
    exe = shutil.which("nvidia-smi")
    if not exe:
        return []
    try:
        out = subprocess.run(
            [exe, "--query-gpu=index,name,memory.total",
             "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=5, check=True,
        ).stdout
    except Exception:
        return []
    gpus = []
    for line in out.strip().splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) != 3:
            continue
        try:
            idx = int(parts[0])
            total_gb = float(parts[2]) / 1024  # memory.total is in MiB
        except ValueError:
            continue
        gpus.append((idx, parts[1], total_gb))
    return gpus


def discover_languages() -> list[str]:
    try:
        return ["auto"] + sorted(LANGUAGES, key=lambda c: LANGUAGES[c].lower())
    except Exception:
        return ["auto"] + _FALLBACK_LANGS


def language_label(code: str) -> str:
    if code == "auto":
        return "Auto-detect"
    try:
        name = LANGUAGES.get(code)
        return f"{name.title()} ({code})" if name else code
    except Exception:
        return code


def discover_models() -> list[str]:
    try:
        return list(whisper.available_models())
    except Exception:
        return list(_FALLBACK_MODELS)


def model_vram_gb(model: str) -> int:
    for kw, gb in _VRAM_BY_KEYWORD.items():
        if kw in model:
            return gb
    return 1


def discover_devices() -> list[tuple[str, str]]:
    devices: list[tuple[str, str]] = []
    for idx, name, _ in _nvidia_smi_gpus():
        devices.append((f"cuda:{idx}", f"{name} (cuda:{idx})"))
    if torch is not None:
        try:
            if importlib.util.find_spec("intel_extension_for_pytorch"):
                if getattr(torch, "xpu", None) and torch.xpu.is_available():
                    for i in range(torch.xpu.device_count()):
                        devices.append((f"xpu:{i}",
                                        f"{torch.xpu.get_device_name(i)} (xpu:{i})"))
        except Exception:
            pass
        try:
            if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
                devices.append(("mps", "Apple Silicon (mps)"))
        except Exception:
            pass
    devices.append(("cpu", "CPU"))
    return devices


# =======================================================
#  Background process worker
# =======================================================
class ProcessWorker(threading.Thread):
    def __init__(self, cmd: list[str], out_queue: queue.Queue, cwd=None):
        super().__init__(daemon=True)
        self.cmd, self.q, self.cwd = cmd, out_queue, cwd
        self._proc: Optional[subprocess.Popen] = None
        self._stopped = False

    def stop(self):
        self._stopped = True
        if self._proc and self._proc.poll() is None:
            try:
                self._proc.terminate()
                try:
                    self._proc.wait(timeout=0.5)
                except subprocess.TimeoutExpired:
                    self._proc.kill()
            except Exception:
                pass

    def run(self):
        self._run_pty() if HAVE_PTY else self._run_pipe()

    def _emit(self, text):
        self.q.put(("text", text))

    def _spawn(self, **kw) -> bool:
        env = {**os.environ, "PYTHONUNBUFFERED": "1"}
        try:
            self._proc = subprocess.Popen(self.cmd, cwd=self.cwd, env=env, **kw)
            return True
        except Exception as e:
            self._emit(f"[ERROR launching process: {e}]\n")
            self.q.put(("done", 1))
            return False

    def _finish(self):
        code = 1
        if self._proc:
            try:
                code = self._proc.wait()
            except Exception:
                code = 1
        self.q.put(("done", code))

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
                    self._emit(data.decode("utf-8", errors="replace"))
        finally:
            try:
                os.close(master)
            except Exception:
                pass
        self._finish()

    def _run_pipe(self):
        if not self._spawn(stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                           bufsize=1, text=True):
            return
        try:
            for line in self._proc.stdout:  # type: ignore[union-attr]
                if self._stopped:
                    break
                self._emit(line)
        except Exception as e:
            self._emit(f"[GUI error reading output: {e}]\n")
        self._finish()


# ============================================================
#  LLM translation (optional alternative to Whisper's built-in translate)
#
#  Whisper's own `--task translate` only goes *to English*. When an LLM engine
#  is chosen, Whisper transcribes in the original language and the LLM then
#  translates the produced files into any target language. Everything here
#  uses the standard library only (urllib), so no extra pip packages.
# ============================================================
LLM_ENGINES = {
    "whisper": "Whisper built-in (to English only)",
    "openai": "LM Studio / OpenAI-compatible (local)",
    "anthropic": "Claude (Anthropic API)",
}
LLM_DEFAULT_ENDPOINT = {"openai": "http://localhost:1234/v1",
                        "anthropic": "https://api.anthropic.com"}
LLM_DEFAULT_MODEL = {"openai": "", "anthropic": "claude-sonnet-5-5"}
LLM_KEY_ENV = {"openai": "OPENAI_API_KEY", "anthropic": "ANTHROPIC_API_KEY"}
LLM_FATAL_STATUS = {None, 401, 403, 404}   # don't retry these


class LLMError(RuntimeError):
    def __init__(self, msg: str, status=None):
        super().__init__(msg)
        self.status = status  # HTTP code, None = unreachable, -1 = timeout


def _http_json(url: str, payload=None, headers=None, timeout: float = 60.0) -> dict:
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    req = urllib.request.Request(
        url, data=data, method="POST" if data is not None else "GET",
        headers={"Content-Type": "application/json", **(headers or {})})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as e:
        body = e.read().decode("utf-8", errors="replace")[:400]
        raise LLMError(f"HTTP {e.code}: {body}", status=e.code) from None
    except (TimeoutError, socket.timeout):
        raise LLMError(f"Request to {url} timed out", status=-1) from None
    except urllib.error.URLError as e:
        if isinstance(e.reason, (TimeoutError, socket.timeout)):
            raise LLMError(f"Request to {url} timed out", status=-1) from None
        raise LLMError(f"Cannot reach {url}: {e.reason}", status=None) from None


class LLMClient:
    """Tiny chat client for an OpenAI-compatible server (LM Studio, Ollama,
    llama.cpp, ...) or the Anthropic Messages API."""

    def __init__(self, provider: str, endpoint: str, model: str,
                 api_key: str = "", timeout: float = 300.0):
        self.provider = provider
        ep = (endpoint or LLM_DEFAULT_ENDPOINT[provider]).strip().rstrip("/")
        if provider == "openai" and not re.search(r"/v\d+$", ep):
            ep += "/v1"
        if provider == "anthropic" and ep.endswith("/v1"):
            ep = ep[:-3]
        self.endpoint, self.model = ep, model.strip()
        self.api_key, self.timeout = api_key.strip(), timeout

    def label(self) -> str:
        name = "Claude" if self.provider == "anthropic" else "LM Studio / OpenAI-compatible"
        return f"{name} ({self.model})" if self.model else name

    def _headers(self) -> dict:
        if self.provider == "anthropic":
            return {"x-api-key": self.api_key, "anthropic-version": "2023-06-01"}
        return {"Authorization": f"Bearer {self.api_key}"} if self.api_key else {}

    def _url(self, path: str) -> str:
        if self.provider == "anthropic":
            return f"{self.endpoint}/v1/{path}"
        return f"{self.endpoint}/{path}"

    def unload(self) -> str:
        """Free the model's (V)RAM on a local server. Only the model used for
        this translation is unloaded; other loaded models are left alone.
        Supports LM Studio (native REST API) and Ollama (keep_alive=0)."""
        if self.provider != "openai":
            return "Cloud model: nothing to unload."
        root = re.sub(r"/v\d+$", "", self.endpoint)      # http://host:port
        try:
            data = _http_json(f"{root}/api/v1/models", headers=self._headers(), timeout=10)
        except LLMError as e:
            if e.status is None:
                raise
            data = None                                   # not LM Studio
        if isinstance(data, dict) and isinstance(data.get("models"), list):
            ids = []
            for m in data["models"]:
                for inst in m.get("loaded_instances") or []:
                    iid = inst.get("id", "")
                    if self.model in (m.get("key"), iid) or iid.startswith(self.model + ":"):
                        ids.append(iid)
            if not ids:
                return f"{self.model} was not loaded; nothing to unload."
            for iid in ids:
                _http_json(f"{root}/api/v1/models/unload", {"instance_id": iid},
                           self._headers(), timeout=30)
            return f"Unloaded {', '.join(ids)} from LM Studio."
        try:                                              # Ollama
            _http_json(f"{root}/api/generate", {"model": self.model, "keep_alive": 0},
                       self._headers(), timeout=30)
            return f"Unloaded {self.model} from Ollama."
        except LLMError as e:
            raise LLMError("this server has no unload API I know of "
                           "(supported: LM Studio 0.4 or newer, Ollama)", e.status) from None

    def list_models(self) -> list[str]:
        data = _http_json(self._url("models"), headers=self._headers(), timeout=10)
        ids = [m.get("id") for m in data.get("data", []) if m.get("id")]
        ids = [i for i in ids if "embed" not in i.lower()]   # skip embedding models
        return ids if self.provider == "anthropic" else sorted(ids)

    def chat(self, system: str, user: str, max_tokens: int = 4096) -> str:
        if self.provider == "anthropic":
            body = {"model": self.model, "max_tokens": max_tokens, "temperature": 0.2,
                    "system": system, "messages": [{"role": "user", "content": user}]}
            data = _http_json(self._url("messages"), body, self._headers(), self.timeout)
            return "".join(b.get("text", "") for b in data.get("content", [])
                           if b.get("type") == "text")
        body = {"model": self.model, "temperature": 0.2, "max_tokens": max_tokens,
                "stream": True,
                "messages": [{"role": "system", "content": system},
                             {"role": "user", "content": user}]}
        return self._stream_until_answer(self._url("chat/completions"), body)

    def _stream_until_answer(self, url: str, body: dict) -> str:
        """Read the reply as it is generated and hang up as soon as it holds a
        complete JSON object. Some local models keep generating (repeating or
        rambling) after the answer is done; closing the connection makes the
        server stop instead of waiting for it to run out of tokens."""
        req = urllib.request.Request(
            url, data=json.dumps(body).encode("utf-8"), method="POST",
            headers={"Content-Type": "application/json", **self._headers()})
        parts: list[str] = []
        plain: list[str] = []     # a server that ignores "stream" sends normal JSON
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                for raw in resp:
                    line = raw.decode("utf-8", errors="replace").strip()
                    if not line.startswith("data:"):
                        plain.append(line)
                        continue
                    data = line[5:].strip()
                    if data == "[DONE]":
                        break
                    try:
                        delta = json.loads(data)["choices"][0].get("delta") or {}
                    except (ValueError, KeyError, IndexError, TypeError):
                        continue
                    piece = delta.get("content") or ""
                    parts.append(piece)
                    if "}" in piece and _complete_json_object("".join(parts)):
                        break      # answer complete: leaving the 'with' closes the connection
        except urllib.error.HTTPError as e:
            body_txt = e.read().decode("utf-8", errors="replace")[:400]
            raise LLMError(f"HTTP {e.code}: {body_txt}", status=e.code) from None
        except (TimeoutError, socket.timeout):
            raise LLMError(f"Request to {url} timed out", status=-1) from None
        except urllib.error.URLError as e:
            if isinstance(e.reason, (TimeoutError, socket.timeout)):
                raise LLMError(f"Request to {url} timed out", status=-1) from None
            raise LLMError(f"Cannot reach {url}: {e.reason}", status=None) from None
        if parts:
            return "".join(parts)
        try:
            return json.loads("".join(plain))["choices"][0]["message"]["content"] or ""
        except (ValueError, KeyError, IndexError, TypeError):
            raise ValueError(f"unexpected response: {''.join(plain)[:200]}")


def _complete_json_object(text: str) -> bool:
    """True once `text` (after any <think> block) contains a whole top-level
    JSON object, i.e. the model has finished writing its answer."""
    if "<think>" in text:
        if "</think>" not in text:
            return False
        text = text.split("</think>", 1)[1]
    start = text.find("{")
    if start < 0:
        return False
    depth, in_str, esc = 0, False, False
    for i in range(start, len(text)):
        ch = text[i]
        if in_str:
            if esc:
                esc = False
            elif ch == "\\":
                esc = True
            elif ch == '"':
                in_str = False
        elif ch == '"':
            in_str = True
        elif ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                try:
                    return isinstance(json.loads(text[start:i + 1]), dict)
                except ValueError:
                    return False
    return False


def _translation_prompt(target: str, source: Optional[str]) -> str:
    src = f" from {source}" if source else ""
    return (f"You are a professional subtitle translator. Translate every line{src} into {target}.\n"
            "The user message is a JSON object. Its \"lines\" field maps line numbers to "
            "consecutive transcript lines to translate. Its \"context\" field, if present, "
            "holds the lines spoken just before them: use it only to understand what is "
            "meant, and do not translate or return it.\n"
            "Reply with ONLY a JSON object with exactly the same keys as \"lines\", where each "
            "value is the translation of that line. Every key must appear in your reply, even "
            "for very short, repeated or unfinished lines. Never merge lines together or move "
            "text between keys. Translate short or ambiguous lines (such as one-word "
            "questions) according to what the surrounding lines mean. "
            "Keep names, numbers and tone. No explanations, no markdown.")


def _parse_reply(raw: str, keys: list[str]) -> dict:
    """Read the model's reply into {key: text}. Accepts the requested JSON
    object, or a plain array if it has exactly one entry per key."""
    raw = re.sub(r"<think>.*?</think>", "", raw, flags=re.S)   # reasoning models
    start, end = raw.find("{"), raw.rfind("}")
    if 0 <= start < end:
        try:
            obj = json.loads(raw[start:end + 1])
            if isinstance(obj, dict) and isinstance(obj.get("lines"), dict):
                obj = obj["lines"]                 # model echoed the wrapper
            if isinstance(obj, dict):
                return {str(k).strip(): v for k, v in obj.items()}
        except ValueError:
            pass
    start, end = raw.find("["), raw.rfind("]")
    if 0 <= start < end:
        arr = json.loads(raw[start:end + 1])
        if isinstance(arr, list) and len(arr) == len(keys):
            return dict(zip(keys, arr))
    raise ValueError("no usable JSON object in reply")


def _needs_translation(text: str) -> bool:
    """Lines like '***', '...', '♪♪' or '[00:12]' have nothing to translate."""
    return any(ch.isalpha() for ch in text)


# ---- per-format readers: return (texts, render(tr) -> new file content) ----
# render() walks the file in order and calls tr(text) once per line, so the
# same sentence can get a different translation in a different place.
Doc = Tuple[List[str], Callable[[Callable[[str], str]], str]]


def _doc_subtitles(content: str) -> Doc:          # .srt and .vtt
    parsed, texts = [], []
    for block in re.split(r"\n\s*\n", content.strip("\n")):
        lines = block.split("\n")
        ts = next((i for i, l in enumerate(lines) if "-->" in l), None)
        if ts is None:                       # WEBVTT header, notes, ...
            parsed.append((lines, None))
            continue
        text = " ".join(l.strip() for l in lines[ts + 1:]).strip()
        parsed.append((lines[:ts + 1], text))
        if text:
            texts.append(text)

    def render(tr) -> str:
        out = ["\n".join(head if text is None else head + [tr(text)])
               for head, text in parsed]
        return "\n\n".join(out) + "\n"
    return texts, render


def _doc_txt(content: str) -> Doc:
    lines = content.split("\n")
    texts = [l.strip() for l in lines if l.strip()]
    return texts, lambda tr: "\n".join(tr(l.strip()) if l.strip() else l for l in lines)


def _doc_tsv(content: str) -> Doc:
    lines = content.split("\n")
    rows = [(i, l.split("\t", 2)) for i, l in enumerate(lines)]
    texts = [p[2].strip() for i, p in rows if i > 0 and len(p) == 3 and p[2].strip()]

    def render(tr) -> str:
        out = []
        for i, parts in rows:
            if i > 0 and len(parts) == 3 and parts[2].strip():
                parts = parts[:2] + [tr(parts[2].strip())]
            out.append("\t".join(parts))
        return "\n".join(out)
    return texts, render


def _doc_json(content: str, target_code: str) -> Doc:
    data = json.loads(content)
    texts = [s.get("text", "").strip() for s in data.get("segments", [])
             if s.get("text", "").strip()]

    def render(tr) -> str:
        new = copy.deepcopy(data)
        for s in new.get("segments", []):
            t = s.get("text", "").strip()
            if t:
                s["text"] = " " + tr(t)
                s.pop("words", None)          # word timings refer to the source text
        new["text"] = "".join(s.get("text", "") for s in new.get("segments", []))
        new["language"] = target_code
        return json.dumps(new, ensure_ascii=False)
    return texts, render


def load_translatable(path: Path, target_code: str) -> Optional[Doc]:
    content = path.read_text(encoding="utf-8").replace("\r\n", "\n")
    suffix = path.suffix.lower()
    if suffix in (".srt", ".vtt"):
        return _doc_subtitles(content)
    if suffix == ".txt":
        return _doc_txt(content)
    if suffix == ".tsv":
        return _doc_tsv(content)
    if suffix == ".json":
        return _doc_json(content, target_code)
    return None


def remove_wordless(path: Path) -> int:
    """Remove lines without any letters ('***', '...', '♪♪') from a Whisper
    output file, keeping everything else intact. Returns how many were removed."""
    content = path.read_text(encoding="utf-8").replace("\r\n", "\n")
    suffix, removed = path.suffix.lower(), 0
    if suffix in (".srt", ".vtt"):
        kept = []
        for block in re.split(r"\n\s*\n", content.strip("\n")):
            lines = block.split("\n")
            ts = next((i for i, l in enumerate(lines) if "-->" in l), None)
            if ts is not None and not _needs_translation(" ".join(lines[ts + 1:])):
                removed += 1
                continue
            kept.append(lines)
        if suffix == ".srt":              # renumber cues 1, 2, 3, ...
            n = 0
            for lines in kept:
                if lines and lines[0].strip().isdigit():
                    n += 1
                    lines[0] = str(n)
        new = "\n\n".join("\n".join(l) for l in kept) + "\n"
    elif suffix == ".txt":
        lines = content.split("\n")
        keep = [l for l in lines if not l.strip() or _needs_translation(l)]
        removed, new = len(lines) - len(keep), "\n".join(keep)
    elif suffix == ".tsv":
        lines = content.split("\n")
        keep = lines[:1] + [l for l in lines[1:]
                            if len(l.split("\t", 2)) < 3 or _needs_translation(l.split("\t", 2)[2])]
        removed, new = len(lines) - len(keep), "\n".join(keep)
    elif suffix == ".json":
        data = json.loads(content)
        segs = data.get("segments", [])
        keep = [s for s in segs if _needs_translation(s.get("text", ""))]
        removed = len(segs) - len(keep)
        for i, s in enumerate(keep):
            s["id"] = i
        data["segments"] = keep
        data["text"] = "".join(s.get("text", "") for s in keep)
        new = json.dumps(data, ensure_ascii=False)
    else:
        return 0
    if removed:
        path.write_text(new, encoding="utf-8")
    return removed


# ---- timings, for "send per time" batching ----
Segment = Tuple[float, float, str]      # (start seconds, end seconds, text)
_TS = r"(?:\d+:)?\d+:\d+(?:[.,]\d+)?"   # 01:02:03.456, 02:03,456, 02:03.456


def _ts_to_sec(ts: str) -> float:
    secs = 0.0
    for part in ts.strip().replace(",", ".").split(":"):
        secs = secs * 60 + float(part)
    return secs


def _fmt_time(secs: float) -> str:
    secs = int(secs)
    h, m, s = secs // 3600, secs % 3600 // 60, secs % 60
    return f"{h}:{m:02d}:{s:02d}" if h else f"{m:02d}:{s:02d}"


def timeline_from_file(path: Path) -> list[Segment]:
    """Segment timings from a Whisper output file (json, srt, vtt or tsv)."""
    content = path.read_text(encoding="utf-8").replace("\r\n", "\n")
    suffix = path.suffix.lower()
    out: list[Segment] = []
    if suffix == ".json":
        for s in json.loads(content).get("segments", []):
            if s.get("text", "").strip():
                out.append((float(s.get("start", 0)), float(s.get("end", 0)), s["text"].strip()))
    elif suffix in (".srt", ".vtt"):
        for block in re.split(r"\n\s*\n", content.strip("\n")):
            lines = block.split("\n")
            for i, line in enumerate(lines):
                m = re.match(rf"\s*({_TS})\s*-->\s*({_TS})", line)
                if m:
                    text = " ".join(l.strip() for l in lines[i + 1:]).strip()
                    if text:
                        out.append((_ts_to_sec(m.group(1)), _ts_to_sec(m.group(2)), text))
                    break
    elif suffix == ".tsv":
        for row in content.split("\n")[1:]:
            parts = row.split("\t", 2)
            if len(parts) == 3 and parts[2].strip():
                try:     # Whisper writes milliseconds
                    out.append((int(parts[0]) / 1000, int(parts[1]) / 1000, parts[2].strip()))
                except ValueError:
                    pass
    return out


def timeline_from_log(lines: list[str]) -> list[Segment]:
    """Segment timings from Whisper's verbose output, e.g.
    '[00:12.000 --> 00:15.500]  Hello there.' (used when only txt is written)."""
    out: list[Segment] = []
    for line in lines:
        m = re.match(rf"\s*\[({_TS})\s*-->\s*({_TS})\]\s*(.*)", line)
        if m and m.group(3).strip():
            out.append((_ts_to_sec(m.group(1)), _ts_to_sec(m.group(2)), m.group(3).strip()))
    return out


class _Cancelled(Exception):
    pass


class LLMTranslateWorker(threading.Thread):
    """Translates Whisper's output files with an LLM in batches and writes
    `<name>.<lang>.<ext>` next to each original. Progress goes to the log
    queue as ("text", ...); completion as ("llm_done", (ok, info))."""

    MAX_LINES_PER_REQUEST = 100   # a busy time window is split above this

    def __init__(self, client: LLMClient, files: list[Path], target_name: str,
                 target_code: str, source_name: Optional[str], batch: int,
                 out_queue: queue.Queue, unload: bool = False,
                 seconds: int = 0, log_timeline: Optional[list] = None):
        """batch: lines per request. seconds > 0 switches to batching by
        time window instead; log_timeline is the fallback source of timings
        when none of the output files has timestamps (txt only)."""
        super().__init__(daemon=True)
        self.client, self.files, self.q = client, files, out_queue
        self.target_name, self.target_code = target_name, target_code
        self.source_name, self.batch = source_name, max(1, batch)
        self.seconds = max(0, seconds)
        self.log_timeline = log_timeline or []
        self.unload_when_done = unload
        self.failed = 0
        self._stop_evt = threading.Event()
        self._unload_lock = threading.Lock()
        self._unloaded = False

    def stop(self):
        self._stop_evt.set()
        if self.unload_when_done:
            # Unload right away: this also aborts the request the model is
            # working on, so Stop doesn't have to wait for it to finish.
            threading.Thread(target=self._unload_model, daemon=True).start()

    def _emit(self, text: str):
        self.q.put(("text", text))

    def _unload_model(self):
        with self._unload_lock:            # Stop and normal finish may race
            if self._unloaded:
                return
            self._unloaded = True
        try:
            self._emit(f"[LLM] {self.client.unload()}\n")
        except Exception as e:
            self._emit(f"[LLM] Could not unload the model: {e}\n")

    def run(self):
        try:
            result = (True, self._run())
        except _Cancelled:
            result = (False, "Translation stopped by user.")
        except Exception as e:
            result = (False, f"{type(e).__name__}: {e}")
        if self.unload_when_done:          # finished, failed or stopped
            self._unload_model()
        self.q.put(("llm_done", result))

    CONTEXT_LINES = 3      # lines before each batch, sent along for meaning only
    PRIMARY_ORDER = (".json", ".srt", ".vtt", ".tsv", ".txt")

    def _run(self):
        docs = {}
        for f in self.files:
            doc = load_translatable(f, self.target_code)
            if doc:
                docs[f] = doc
        if not docs:
            raise RuntimeError("No translatable output files were found.")

        # One ordered sequence of lines, taken from the most exact file. Every
        # occurrence is translated in its own place, so a repeated short line
        # ('Waar?') can get a different translation depending on context.
        rank = {s: i for i, s in enumerate(self.PRIMARY_ORDER)}
        primary = min(docs, key=lambda f: rank.get(f.suffix.lower(), 99))
        seq = docs[primary][0]
        todo = [i for i, t in enumerate(seq) if _needs_translation(t)]
        skipped = len(seq) - len(todo)     # '***', '♪': copied, not sent
        note = f" ({skipped} without words kept as-is)" if skipped else ""
        self._emit(f"\n[LLM] Translating {len(todo)} line(s){note} from {len(docs)} file(s) "
                   f"to {self.target_name} with {self.client.label()}\n")

        batches = self._time_batches(primary, seq, todo) if self.seconds else None
        if batches is None:
            batches = [(f"{min(i + self.batch, len(todo))}/{len(todo)} lines",
                        todo[i:i + self.batch]) for i in range(0, len(todo), self.batch)]
        result = list(seq)
        for label, idxs in batches:
            if self._stop_evt.is_set():
                raise _Cancelled
            if idxs:                      # empty = a skipped (silent) stretch, log only
                out = self._translate([seq[j] for j in idxs], self._context_before(seq, idxs[0]))
                for j, tr in zip(idxs, out):
                    result[j] = tr
            self._emit(f"[LLM] {label}\n")

        # k-th time a line appears -> its k-th translation (same order in every format)
        occ: dict[str, list[str]] = {}
        for src, tr in zip(seq, result):
            occ.setdefault(src, []).append(tr)

        # lines that only exist in the other formats (e.g. srt cues split
        # differently by --max_line_width) are translated separately
        extra = list(dict.fromkeys(
            t for f, (texts, _) in docs.items() if f != primary
            for t in texts if t not in occ and _needs_translation(t)))
        if extra:
            self._emit(f"[LLM] {len(extra)} line(s) only appear in the other formats; "
                       f"translating them too\n")
            for i in range(0, len(extra), self.batch):
                if self._stop_evt.is_set():
                    raise _Cancelled
                chunk = extra[i:i + self.batch]
                for src, tr in zip(chunk, self._translate(chunk, [])):
                    occ[src] = [tr]

        written = []
        for path, (_, render) in docs.items():
            seen: dict[str, int] = {}

            def tr(text: str, seen=seen) -> str:
                k = seen.get(text, 0)
                seen[text] = k + 1
                options = occ.get(text)
                return options[min(k, len(options) - 1)] if options else text
            out = path.with_name(f"{path.stem}.{self.target_code}{path.suffix}")
            out.write_text(render(tr), encoding="utf-8")
            written.append(out)
        return written, self.failed

    def _context_before(self, seq: list[str], first: int) -> list[str]:
        ctx = []
        for j in range(first - 1, -1, -1):
            if len(ctx) == self.CONTEXT_LINES:
                break
            if _needs_translation(seq[j]):
                ctx.insert(0, seq[j])
        return ctx

    def _start_times(self, primary: Path, seq: list[str]):
        """A start time for every line in seq, from the primary file if it has
        timestamps, else from Whisper's verbose log. Returns
        (starts, duration, source, lines_without_own_timestamp) or None."""
        timeline, source = [], ""
        if primary.suffix.lower() != ".txt":
            try:
                timeline, source = timeline_from_file(primary), primary.name
            except Exception:
                timeline = []
        if not timeline:
            timeline, source = self.log_timeline, "Whisper's log"
        if not timeline:
            return None
        duration = max(end for _, end, _ in timeline)
        # '***' lines are never translated; leaving them out keeps a long silent
        # stretch (dozens of them in a row) from breaking the matching below
        timeline = [seg for seg in timeline if _needs_translation(seg[2])]
        # match lines to timings in order (a short look-ahead skips stray log lines)
        starts: list[Optional[float]] = [None] * len(seq)
        pos = 0
        for i, text in enumerate(seq):
            for q in range(pos, min(pos + 50, len(timeline))):
                if timeline[q][2] == text:
                    starts[i], pos = timeline[q][0], q + 1
                    break
        missing = sum(1 for s, t in zip(starts, seq) if s is None and _needs_translation(t))
        last = 0.0
        for i, s in enumerate(starts):       # unmatched: stay with the line before
            starts[i] = last = s if s is not None else last
        return starts, duration, source, missing

    def _time_batches(self, primary: Path, seq: list[str], todo: list[int]):
        """Group lines into windows of `seconds` by start time: a 65 s file
        with 10 s windows gives 7 windows. Silent windows are skipped. Returns
        None (= use line batches) when no timings are available."""
        timing = self._start_times(primary, seq)
        if timing is None:
            self._emit(f"[LLM] No timestamps found (json/srt/vtt/tsv or Whisper's log); "
                       f"sending {self.batch} lines per request instead\n")
            return None
        starts, duration, source, missing = timing
        n_windows = max(1, -(-int(duration * 1000) // (self.seconds * 1000)))   # ceil
        windows: list[list[int]] = [[] for _ in range(n_windows)]
        for i in todo:
            windows[min(int(starts[i] // self.seconds), n_windows - 1)].append(i)

        cap = self.MAX_LINES_PER_REQUEST
        batches = []
        end_of = lambda w: _fmt_time(min((w + 1) * self.seconds, duration))
        empty_from = None                 # start of a run of windows without speech
        for w, idxs in enumerate(windows + [[None]]):   # sentinel closes a final run
            if not idxs:
                empty_from = w if empty_from is None else empty_from
                continue
            if empty_from is not None:    # report the silent stretch instead of skipping numbers
                a, b = empty_from + 1, w
                which = f"Window {a}" if a == b else f"Windows {a}-{b}"
                batches.append((f"{which}/{n_windows} ({_fmt_time(empty_from * self.seconds)}-"
                                f"{end_of(w - 1)}): no speech, skipped", []))
                empty_from = None
            if w == n_windows:
                break
            span = f"{_fmt_time(w * self.seconds)}-{end_of(w)}"
            for j in range(0, len(idxs), cap):
                part = f", part {j // cap + 1}" if len(idxs) > cap else ""
                batches.append((f"Window {w + 1}/{n_windows} ({span}{part}): "
                                f"{len(idxs[j:j + cap])} line(s)", idxs[j:j + cap]))
        with_speech = sum(1 for w in windows if w)
        self._emit(f"[LLM] {n_windows} window(s) of {self.seconds} s over {_fmt_time(duration)} "
                   f"(timings from {source}); {with_speech} contain speech\n")
        if missing:
            self._emit(f"[LLM] {missing} line(s) had no timestamp of their own and were kept "
                       f"with the line before them\n")
        if any(len(w) > cap for w in windows):
            self._emit(f"[LLM] Windows with more than {cap} lines are sent in parts\n")
        return batches

    def _request(self, items: dict, context: list[str]) -> dict:
        """One request for numbered lines. Retries only on network errors or
        unreadable replies; returns every valid line that came back (which
        may be fewer than were sent)."""
        system = _translation_prompt(self.target_name, self.source_name)
        payload = {"context": context, "lines": items} if context else {"lines": items}
        # Output cap: generous per line, plus room for models that think first.
        # Stops a model that never ends its reply from running for minutes.
        max_tokens = min(16384, 2048 + 200 * len(items))
        for attempt in range(1, 4):
            if self._stop_evt.is_set():
                raise _Cancelled
            try:
                got = _parse_reply(
                    self.client.chat(system, json.dumps(payload, ensure_ascii=False),
                                     max_tokens=max_tokens),
                    list(items))
                return {k: v.strip() for k, v in got.items()
                        if k in items and isinstance(v, str) and v.strip()}
            except LLMError as e:
                if self._stop_evt.is_set():   # request aborted by Stop/unload
                    raise _Cancelled
                if e.status in LLM_FATAL_STATUS:
                    raise
                self._emit(f"[LLM] Request failed ({e}); retrying ({attempt}/3)\n")
            except ValueError as e:   # includes json.JSONDecodeError
                if self._stop_evt.is_set():
                    raise _Cancelled
                self._emit(f"[LLM] Unreadable reply ({e}); retrying ({attempt}/3)\n")
        return {}

    def _translate(self, texts: list[str], context: list[str]) -> list[str]:
        """Translate a batch. Lines the model leaves out are re-sent on their
        own (with the same context), instead of redoing the whole batch."""
        pending = {str(i + 1): t for i, t in enumerate(texts)}
        done: dict[str, str] = {}
        for _ in range(3):
            if not pending:
                break
            got = self._request(pending, context)
            done.update(got)
            missing = {k: v for k, v in pending.items() if k not in got}
            if missing and got:
                self._emit(f"[LLM] {len(got)}/{len(pending)} lines came back; "
                           f"re-sending the {len(missing)} missing line(s)\n")
            pending = missing
            if not got:          # whole request failed: go line by line below
                break
        for k, text in list(pending.items()):   # last resort: one line per request
            got = self._request({"1": text}, context)
            if "1" in got:
                done[k] = got["1"]
                del pending[k]
        if pending:
            self.failed += len(pending)
            self._emit(f"[LLM] Could not translate {len(pending)} line(s); kept the original text\n")
        return [done.get(str(i + 1), t) for i, t in enumerate(texts)]


# ============================================================
#  Main application
# ============================================================
class WhisperDPG:
    TASKS = ["transcribe", "translate"]
    SEND_PER = {"Lines": "lines", "Time (seconds)": "time"}   # LLM batching mode
    OUTPUT_FORMATS = ["txt", "vtt", "srt", "tsv", "json", "all"]
    STRIP_EXTS = OUTPUT_FORMATS[:-1] + ["doc", "docx", "pdf", "csv",
                                        "mp3", "wav", "mp4"]
    WARNING_KEYWORDS = ("UserWarning", "FutureWarning", "DeprecationWarning",
                        "FP16 is not supported", "Performing inference on CPU")
    SETTINGS_PATH = Path.home() / ".config" / "whisper-gui" / "settings.ini"
    DEFAULT_OUTPUT_DIR = Path.home() / "Whisper-Transcripts"
    MAX_LOG_CHARS = 200_000

    # Window defaults. Card heights are computed dynamically on resize (see
    # _relayout); these are only the *minimum* heights a card may shrink to.
    VIEWPORT_W = 960
    VIEWPORT_H = 1000
    COL_W = 280
    LABEL_GAP = 48
    MIN_CONFIG = 80
    MIN_OPTIONS = 250
    MIN_CONTROL = 116
    MIN_OUTPUT = 120
    H_TRANSLATE = 86        # translation card, one row (engine/target/batch)
    H_TRANSLATE_LLM = 150   # two rows (+ endpoint/model/API key) when an LLM is used

    def __init__(self):
        self.languages = discover_languages()
        self.lang_labels = [language_label(c) for c in self.languages]
        self._lang_by_label = dict(zip(self.lang_labels, self.languages))
        self.models = discover_models()
        self.devices = discover_devices()
        self.device_labels = [d[1] for d in self.devices]
        self._device_by_label = {lbl: did for did, lbl in self.devices}

        # Translation engines and per-provider endpoint/model memory. The target
        # language is the "Language" field in Transcription Options.
        self.engine_labels = list(LLM_ENGINES.values())
        self._engine_by_label = {v: k for k, v in LLM_ENGINES.items()}
        self._llm_mem = {p: {"endpoint": LLM_DEFAULT_ENDPOINT[p], "model": LLM_DEFAULT_MODEL[p]}
                         for p in LLM_DEFAULT_ENDPOINT}
        self._engine_prev = "whisper"
        self.llm_worker: Optional[LLMTranslateWorker] = None
        self._job: dict = {}
        self._viewport_ready = False

        self.theme = "light"
        self.worker: Optional[ProcessWorker] = None
        self.out_q: queue.Queue = queue.Queue()
        self.custom_name: Optional[str] = None
        self.log_clean: list[str] = []
        self.log_warnings: list[str] = []
        self.live_buf: list[str] = []
        self._partial = ""          # unfinished last line of Whisper's output
        self._last_dirs: dict[str, str] = {}

        self._themes: dict[str, int] = {}
        self._fonts: dict[str, int] = {}
        self._muted_tags: list[str] = []
        self._title_tags: list[str] = []
        self._card_tags: list[str] = []

    # =====================================================================
    #  Build
    # =====================================================================
    def build(self):
        dpg.create_context()
        self._load_fonts()
        self._build_themes()
        self._build_main_window()
        dpg.create_viewport(title="Whisper GUI", width=self.VIEWPORT_W,
                            height=self.VIEWPORT_H, min_width=940, min_height=760)
        dpg.setup_dearpygui()
        dpg.set_primary_window("primary", True)
        if self._fonts.get("base"):
            dpg.bind_font(self._fonts["base"])
        self._apply_theme()
        dpg.set_viewport_resize_callback(self._relayout)
        dpg.set_frame_callback(1, self._on_frame)
        dpg.show_viewport()
        self._viewport_ready = True
        self._relayout()

    # ---- system fonts ------------------------------------------------------ #
    def _find_system_font(self, style: str) -> Optional[str]:
        """Return path to a system font file. style = 'regular', 'bold', or 'mono'."""
        system = platform.system()

        # ---- Windows ----
        if system == "Windows":
            fonts_dir = Path("C:/Windows/Fonts")
            if style == "regular":
                candidates = ["segoeui.ttf", "arial.ttf", "calibri.ttf"]
            elif style == "bold":
                candidates = ["segoeuib.ttf", "arialbd.ttf", "calibrib.ttf"]
            else:  # mono
                candidates = ["consola.ttf", "cour.ttf", "lucon.ttf"]
            for cand in candidates:
                p = fonts_dir / cand
                if p.exists():
                    return str(p)

        # ---- macOS ----
        elif system == "Darwin":
            if style == "regular":
                candidates = ["/System/Library/Fonts/SFNS.ttf",
                              "/System/Library/Fonts/Helvetica.ttc",
                              "/Library/Fonts/Arial.ttf"]
            elif style == "bold":
                candidates = ["/System/Library/Fonts/SFNS.ttf",  # same file, but DPG will render as is
                              "/System/Library/Fonts/Helvetica.ttc",
                              "/Library/Fonts/Arial Bold.ttf"]
            else:  # mono
                candidates = ["/System/Library/Fonts/SFNSMono.ttf",
                              "/System/Library/Fonts/Menlo.ttc"]
            for p in candidates:
                if Path(p).exists():
                    return p

        # ---- Linux (no external commands, just common paths) ----
        else:  # Linux & others
            system_font_path = "/usr/share/fonts"
            if style == "regular":
                candidates = [f"{system_font_path}/TTF/{f}" for f in ("DejaVuSans.ttf", "LiberationSans-Regular.ttf", "NotoSans-Regular.ttf")] + \
             [f"/usr/share/fonts/{d}/{f}" for d,f in [("dejavu","DejaVuSans.ttf"), ("liberation","LiberationSans-Regular.ttf"), ("noto","NotoSans-Regular.ttf")]]
            elif style == "bold":
                candidates = [f"{system_font_path}/TTF/{f}" for f in ("DejaVuSans-Bold.ttf", "LiberationSans-Bold.ttf", "NotoSans-Bold.ttf")] + \
             [f"/usr/share/fonts/{d}/{f}" for d,f in [("dejavu","DejaVuSans-Bold.ttf"), ("liberation","LiberationSans-Bold.ttf"), ("noto","NotoSans-Bold.ttf")]]
            else:  # mono
                candidates = [f"{system_font_path}/TTF/{f}" for f in ("DejaVuSansMono.ttf", "LiberationMono-Regular.ttf")] + \
             [f"/usr/share/fonts/{d}/{f}" for d,f in [("dejavu","DejaVuSansMono.ttf"), ("liberation","LiberationMono-Regular.ttf")]]
            for p in candidates:
                if Path(p).exists():
                    return p

        return None

    # ---- fonts using pyfonts ------------------------------------------- #
    def _load_fonts(self):
        """Load system sans-serif fonts for cross‑platform bold headers.
        Falls back to DPG's default font if nothing is found."""
        with dpg.font_registry():
            # Try to find a regular sans-serif font
            regular_path = self._find_system_font("regular")
            # Try to find a bold variant (separate file)
            bold_path = self._find_system_font("bold")

            if regular_path:
                try:
                    self._fonts["base"] = dpg.add_font(regular_path, FONT_SIZE_BASE)
                    # If a bold font exists, use it; otherwise reuse the regular font
                    bold_font_path = bold_path if bold_path else regular_path
                    self._fonts["bold"] = dpg.add_font(bold_font_path, FONT_SIZE_BASE)
                    self._fonts["header"] = dpg.add_font(bold_font_path, FONT_SIZE_HEADER)
                    self._fonts["title"] = dpg.add_font(bold_font_path, FONT_SIZE_TITLE)

                    # Monospace font
                    mono_path = self._find_system_font("mono")
                    if mono_path:
                        self._fonts["mono"] = dpg.add_font(mono_path, FONT_SIZE_MONO)
                    else:
                        self._fonts["mono"] = self._fonts["base"]
                    return
                except Exception as e:
                    print(f"Font loading error: {e}")

        # Fallback: Dear PyGui's default font
        print("No system font found – using Dear PyGui default font")
        self._fonts["base"] = None
        self._fonts["bold"] = None
        self._fonts["header"] = None
        self._fonts["title"] = None
        self._fonts["mono"] = None
    
    # ---- themes -------------------------------------------------------- #
    def _build_themes(self):
        for name, p in PALETTES.items():
            with dpg.theme() as theme:
                with dpg.theme_component(dpg.mvAll):
                    C, S = dpg.add_theme_color, dpg.add_theme_style
                    C(dpg.mvThemeCol_WindowBg, p["bg"])
                    C(dpg.mvThemeCol_ChildBg, p["card"])
                    C(dpg.mvThemeCol_PopupBg, p["card"])
                    C(dpg.mvThemeCol_Border, p["border"])
                    C(dpg.mvThemeCol_Text, p["text"])
                    C(dpg.mvThemeCol_TextDisabled, p["muted"])
                    C(dpg.mvThemeCol_FrameBg, p["field"])
                    C(dpg.mvThemeCol_FrameBgHovered, p["field"])
                    C(dpg.mvThemeCol_FrameBgActive, p["field"])
                    C(dpg.mvThemeCol_Button, p["accent"])
                    C(dpg.mvThemeCol_ButtonHovered, p["accent_hover"])
                    C(dpg.mvThemeCol_ButtonActive, p["accent_active"])
                    C(dpg.mvThemeCol_Header, p["accent"])
                    C(dpg.mvThemeCol_HeaderHovered, p["accent_hover"])
                    C(dpg.mvThemeCol_HeaderActive, p["accent_active"])
                    C(dpg.mvThemeCol_CheckMark, p["accent"])
                    C(dpg.mvThemeCol_Separator, p["border"])
                    C(dpg.mvThemeCol_ScrollbarBg, p["card"])
                    C(dpg.mvThemeCol_ScrollbarGrab, p["scrollbar"])
                    C(dpg.mvThemeCol_ScrollbarGrabHovered, p["muted"])
                    C(dpg.mvThemeCol_TitleBg, p["bg"])
                    C(dpg.mvThemeCol_TitleBgActive, p["bg"])
                    # Table colors -- used internally by the file/folder
                    # browse dialogs. Left unset, these fall back to
                    # ImGui's built-in dark defaults regardless of theme,
                    # which combined with our dark Text color made the
                    # file browser unreadable in light mode.
                    C(dpg.mvThemeCol_TableHeaderBg, p["card_inner"])
                    C(dpg.mvThemeCol_TableBorderStrong, p["border"])
                    C(dpg.mvThemeCol_TableBorderLight, p["border"])
                    C(dpg.mvThemeCol_TableRowBg, p["card"])
                    C(dpg.mvThemeCol_TableRowBgAlt, p["card_inner"])
                    C(dpg.mvThemeCol_MenuBarBg, p["card"])
                    C(dpg.mvThemeCol_NavHighlight, p["accent"])
                    C(dpg.mvThemeCol_ResizeGrip, p["border"])
                    C(dpg.mvThemeCol_ResizeGripHovered, p["accent_hover"])
                    C(dpg.mvThemeCol_ResizeGripActive, p["accent_active"])
                    C(dpg.mvThemeCol_Tab, p["card_inner"])
                    C(dpg.mvThemeCol_TabHovered, p["accent_hover"])
                    C(dpg.mvThemeCol_TabActive, p["accent"])
                    C(dpg.mvThemeCol_DragDropTarget, p["accent"])
                    S(dpg.mvStyleVar_FrameRounding, 6)
                    S(dpg.mvStyleVar_ChildRounding, 10)
                    S(dpg.mvStyleVar_WindowRounding, 10)
                    S(dpg.mvStyleVar_PopupRounding, 10)
                    S(dpg.mvStyleVar_GrabRounding, 6)
                    S(dpg.mvStyleVar_ScrollbarRounding, 8)
                    S(dpg.mvStyleVar_FramePadding, 10, 5)
                    S(dpg.mvStyleVar_WindowPadding, 14, 11)
                    S(dpg.mvStyleVar_ItemSpacing, 9, 6)
                    S(dpg.mvStyleVar_ItemInnerSpacing, 7, 4)
                    S(dpg.mvStyleVar_ChildBorderSize, 1)
                    S(dpg.mvStyleVar_FrameBorderSize, 1)
                # Disabled widgets (e.g. translation fields while Task is
                # 'transcribe', or EXECUTE while running) get muted colours.
                with dpg.theme_component(dpg.mvAll, enabled_state=False):
                    C(dpg.mvThemeCol_Text, p["muted"])
                    C(dpg.mvThemeCol_Border, p["border"])
                    C(dpg.mvThemeCol_FrameBg, p["card_inner"])
                    C(dpg.mvThemeCol_FrameBgHovered, p["card_inner"])
                    C(dpg.mvThemeCol_FrameBgActive, p["card_inner"])
                    C(dpg.mvThemeCol_Button, p["border"])
                    C(dpg.mvThemeCol_ButtonHovered, p["border"])
                    C(dpg.mvThemeCol_ButtonActive, p["border"])
                    S(dpg.mvStyleVar_FrameRounding, 6)
                    S(dpg.mvStyleVar_FramePadding, 10, 5)
                    S(dpg.mvStyleVar_FrameBorderSize, 1)
            self._themes[name] = theme

        self._themes["btn_exec"] = dpg.add_theme()
        self._themes["btn_stop"] = dpg.add_theme()
        self._themes["btn_accent"] = dpg.add_theme()
        self._themes["card"] = dpg.add_theme()

    def _rebuild_dynamic_themes(self):
        p = PALETTES[self.theme]
        for key, base, hov, act in (
                ("btn_exec", "exec", "exec_hover", "exec_active"),
                ("btn_stop", "stop", "stop_hover", "stop_active"),
                ("btn_accent", "accent", "accent_hover", "accent_active")):
            dpg.delete_item(self._themes[key], children_only=True)
            with dpg.theme_component(dpg.mvButton, parent=self._themes[key]):
                dpg.add_theme_color(dpg.mvThemeCol_Button, p[base])
                dpg.add_theme_color(dpg.mvThemeCol_ButtonHovered, p[hov])
                dpg.add_theme_color(dpg.mvThemeCol_ButtonActive, p[act])
                dpg.add_theme_color(dpg.mvThemeCol_Text, (255, 255, 255))
                dpg.add_theme_style(dpg.mvStyleVar_FrameRounding, 7)
        dpg.delete_item(self._themes["card"], children_only=True)
        with dpg.theme_component(dpg.mvChildWindow, parent=self._themes["card"]):
            dpg.add_theme_color(dpg.mvThemeCol_ChildBg, p["card"])
            dpg.add_theme_color(dpg.mvThemeCol_Border, p["border"])
            dpg.add_theme_style(dpg.mvStyleVar_WindowPadding, 14, 11)
            dpg.add_theme_style(dpg.mvStyleVar_ChildRounding, 10)

    def _apply_theme(self):
        self._rebuild_dynamic_themes()
        dpg.bind_theme(self._themes[self.theme])
        if dpg.does_item_exist("run_btn"):
            dpg.bind_item_theme("run_btn", self._themes["btn_exec"])
            dpg.bind_item_theme("stop_btn", self._themes["btn_stop"])
        for tag in self._card_tags:
            if dpg.does_item_exist(tag):
                dpg.bind_item_theme(tag, self._themes["card"])
        p = PALETTES[self.theme]
        for tag in self._muted_tags:
            if dpg.does_item_exist(tag):
                dpg.configure_item(tag, color=p["muted"])
        for tag in self._title_tags:
            if dpg.does_item_exist(tag):
                dpg.configure_item(tag, color=p["title"])
        self._refresh_vram()

    def toggle_theme(self):
        self.theme = "dark" if self.theme == "light" else "light"
        self._apply_theme()

    # ---- small UI helpers ---------------------------------------------- #
    def _header(self, text: str):
        """A bold section heading with larger font."""
        tag = dpg.generate_uuid()
        dpg.add_text(text, tag=tag, color=PALETTES[self.theme]["title"])
        # Use header font (bold, larger size)
        if self._fonts.get("header"):
            dpg.bind_item_font(tag, self._fonts["header"])
        elif self._fonts.get("bold"):
            dpg.bind_item_font(tag, self._fonts["bold"])
        self._title_tags.append(tag)

    def _caption(self, text: str, tag=None):
        """A small secondary (muted) caption above a control."""
        tag = tag or dpg.generate_uuid()
        dpg.add_text(text, tag=tag, color=PALETTES[self.theme]["muted"])
        self._muted_tags.append(tag)

    def _card(self, name: str, height: int):
        """A panel whose height is managed dynamically. Scrollbar appears only
        when the content genuinely overflows (no_scrollbar=False)."""
        self._card_tags.append(name)
        return dpg.child_window(height=height, border=True, tag=name,
                                autosize_x=True, no_scrollbar=False)

    # ---- layout -------------------------------------------------------- #
    def _build_main_window(self):
        # Scrollbar appears only if the window is shrunk below what fits.
        with dpg.window(tag="primary"):
            # Title bar row: title on the left, theme toggle pinned to the right.
            with dpg.group(horizontal=True, tag="titlebar"):
                t = dpg.generate_uuid()
                dpg.add_text("Whisper GUI", tag=t, color=PALETTES[self.theme]["title"])
                # Use title font (largest, bold)
                if self._fonts.get("title"):
                    dpg.bind_item_font(t, self._fonts["title"])
                elif self._fonts.get("bold"):
                    dpg.bind_item_font(t, self._fonts["bold"])
                self._title_tags.append(t)
                dpg.add_spacer(tag="title_spacer", width=800)
                dpg.add_button(label="Toggle theme", callback=self.toggle_theme,
                               width=130)

            # ---- Configuration ---- #
            self._header("Configuration")
            with self._card("card_config", self.MIN_CONFIG):
                self._caption("Whisper executable")
                with dpg.group(horizontal=True):
                    dpg.add_input_text(tag="exe", hint="Path to whisper executable",
                                       width=-250)
                    dpg.add_button(label="Browse", width=105,
                                   callback=lambda: self._open_file("exe"))
                    dpg.add_button(label="Auto-detect", width=115,
                                   callback=self.autodetect)

            # ---- Transcription Options ---- #
            self._header("Transcription Options")
            with self._card("card_options", self.MIN_OPTIONS):
                with dpg.group(horizontal=True):
                    with dpg.group():
                        self._caption("Input file")
                        with dpg.group(horizontal=True):
                            dpg.add_input_text(tag="audio", width=-122)
                            dpg.add_button(label="Pick File", width=105,
                                           callback=lambda: self._open_file("audio", media=True))
                self._caption("Output directory")
                with dpg.group(horizontal=True):
                    dpg.add_input_text(tag="outdir", width=-122,
                                       hint="Blank = default (input folder, else ~/Whisper-Transcripts)")
                    dpg.add_button(label="Browse", width=105, callback=self._open_dir)
                self._caption("Output filename")
                with dpg.group(horizontal=True):
                    dpg.add_input_text(tag="outname", width=-122,
                                       hint="Leave empty to use input filename (default)")
                    dpg.add_checkbox(label="Remove ***", tag="drop_wordless",
                                     default_value=True)
                    with dpg.tooltip("drop_wordless"):
                        dpg.add_text("Remove lines without any words (such as ***, ... or ♪♪)\n"
                                     "from the output files and from Live Output.\n"
                                     "Whisper writes these during music or silence.")
                dpg.add_spacer(height=2)
                with dpg.group(horizontal=True):
                    with dpg.group():
                        self._caption("Task")
                        dpg.add_combo(self.TASKS, tag="task",
                                      default_value="transcribe", width=self.COL_W,
                                      callback=self._safe(self._update_translate_ui))
                    dpg.add_spacer(width=self.LABEL_GAP)
                    with dpg.group():
                        # becomes "Translate to" when an LLM translates
                        self._caption("Language", tag="language_caption")
                        dpg.add_combo(self.lang_labels, tag="language",
                                      default_value=self.lang_labels[0], width=self.COL_W)
                with dpg.group(horizontal=True):
                    with dpg.group():
                        self._caption("Model")
                        dpg.add_combo(self.models, tag="model",
                                      default_value=self._default_model(),
                                      width=self.COL_W, callback=self._refresh_vram)
                    dpg.add_spacer(width=self.LABEL_GAP)
                    with dpg.group():
                        self._caption("Output format")
                        dpg.add_combo(self.OUTPUT_FORMATS, tag="format",
                                      default_value="txt", width=self.COL_W)
                with dpg.group(horizontal=True):
                    with dpg.group():
                        self._caption("Device")
                        dpg.add_combo(self.device_labels, tag="device",
                                      default_value=self.device_labels[0],
                                      width=self.COL_W, callback=self._refresh_vram)
                    dpg.add_spacer(width=self.LABEL_GAP)
                    with dpg.group():
                        self._caption("VRAM check")
                        dpg.add_text("", tag="vram_status")
                dpg.add_spacer(height=2)
                self._caption("Extra CLI arguments")
                dpg.add_input_text(tag="extra", width=-1,
                                   hint="e.g. --temperature 0.0 --word_timestamps True")

            # ---- Translation ---- #
            self._header("Translation")
            with self._card("card_translate", self.H_TRANSLATE):
                with dpg.group(horizontal=True):
                    with dpg.group():
                        self._caption("Engine (used when Task = translate)")
                        dpg.add_combo(self.engine_labels, tag="llm_engine",
                                      default_value=self.engine_labels[0], width=self.COL_W,
                                      callback=self._safe(self._on_engine_change))
                    dpg.add_spacer(width=self.LABEL_GAP)
                    with dpg.group():
                        self._caption("Send per")
                        dpg.add_combo(list(self.SEND_PER), tag="llm_send_per",
                                      default_value="Lines", width=self.COL_W - 120,
                                      callback=self._safe(self._update_translate_ui))
                    dpg.add_spacer(width=self.LABEL_GAP // 2)
                    # only one of these two is visible, depending on "Send per"
                    with dpg.group(tag="grp_lines"):
                        self._caption("Lines/request")
                        dpg.add_input_int(tag="llm_batch", default_value=25, width=100,
                                          min_value=1, max_value=200,
                                          min_clamped=True, max_clamped=True)
                    with dpg.group(tag="grp_seconds", show=False):
                        self._caption("Seconds/request")
                        dpg.add_input_int(tag="llm_seconds", default_value=60, width=100,
                                          min_value=1, max_value=3600,
                                          min_clamped=True, max_clamped=True)
                    dpg.add_spacer(width=self.LABEL_GAP // 2)
                    with dpg.group():
                        self._caption("After translation")
                        dpg.add_checkbox(label="Unload model", tag="llm_unload",
                                         default_value=True)
                with dpg.group(horizontal=True, tag="llm_row2", show=False):
                    with dpg.group():
                        self._caption("Endpoint URL")
                        dpg.add_input_text(tag="llm_endpoint", width=self.COL_W)
                    dpg.add_spacer(width=self.LABEL_GAP)
                    with dpg.group():
                        self._caption("Model")
                        with dpg.group(horizontal=True):
                            dpg.add_input_text(tag="llm_model", width=self.COL_W - 79,
                                               hint="model id")
                            dpg.add_button(label="Fetch", tag="llm_fetch", width=70,
                                           callback=self._safe(self.fetch_models))
                    dpg.add_spacer(width=self.LABEL_GAP // 2)
                    with dpg.group():
                        self._caption("API key")
                        dpg.add_input_text(tag="llm_key", password=True, width=200)

            # ---- Control ---- #
            self._header("Control")
            with self._card("card_control", self.MIN_CONTROL):
                with dpg.group(horizontal=True):
                    dpg.add_button(label="Show Full Command",
                                   callback=self.update_preview, width=180)
                    dpg.add_input_text(tag="preview", readonly=True, width=-1)
                dpg.add_spacer(height=2)
                with dpg.group(horizontal=True):
                    dpg.add_button(label="EXECUTE", tag="run_btn",
                                   callback=self._safe(self.on_execute), width=-150, height=38)
                    dpg.add_button(label="STOP", tag="stop_btn",
                                   callback=self._safe(self.on_stop), width=140, height=38,
                                   enabled=False)

            # ---- Live Output ---- #
            self._header("Live Output")
            with self._card("card_output", self.MIN_OUTPUT):
                live = dpg.add_input_text(tag="live", multiline=True, readonly=True,
                                          width=-1, height=-36)
                if self._fonts.get("mono"):
                    dpg.bind_item_font(live, self._fonts["mono"])
                with dpg.group(horizontal=True):
                    dpg.add_button(label="Copy to Clipboard", width=170,
                                   callback=self.copy_clipboard)
                    dpg.add_button(label="Clear Log", width=110, callback=self.clear_log)

        # bold font on the action buttons + mono on preview
        for tag in ("run_btn", "stop_btn"):
            if self._fonts.get("bold") and dpg.does_item_exist(tag):
                dpg.bind_item_font(tag, self._fonts["bold"])
        if self._fonts.get("mono") and dpg.does_item_exist("preview"):
            dpg.bind_item_font("preview", self._fonts["mono"])

        self._load_settings()
        self._refresh_vram()
        self._update_translate_ui()

    def _default_model(self) -> str:
        return "medium" if "medium" in self.models else self.models[0]

    # ---- translation card state ---------------------------------------- #
    def _engine(self) -> str:
        return self._engine_by_label.get(self._val("llm_engine"), "whisper")

    def _llm_active(self) -> bool:
        """True when Whisper should transcribe and an LLM should translate."""
        return self._val("task") == "translate" and self._engine() != "whisper"

    def _target(self) -> tuple[str, str]:
        """With an LLM, the Language field is the language to translate to."""
        code = self._lang_code()
        return code, LANGUAGES.get(code, code).title()

    def _batch(self) -> int:
        try:
            return max(1, min(200, int(dpg.get_value("llm_batch"))))
        except Exception:
            return 25

    def _send_per(self) -> str:
        return self.SEND_PER.get(self._val("llm_send_per"), "lines")

    def _seconds(self) -> int:
        try:
            return max(1, min(3600, int(dpg.get_value("llm_seconds"))))
        except Exception:
            return 60

    def _api_key(self) -> str:
        eng = self._engine()
        return self._val("llm_key") or os.environ.get(LLM_KEY_ENV.get(eng, ""), "")

    def _make_client(self) -> LLMClient:
        eng = self._engine()
        return LLMClient(eng, self._val("llm_endpoint") or LLM_DEFAULT_ENDPOINT[eng],
                         self._val("llm_model"), self._api_key())

    def _on_engine_change(self):
        """Swap endpoint/model fields when switching provider, remembering
        what was typed for the previous one."""
        prev, eng = self._engine_prev, self._engine()
        if prev in self._llm_mem:
            self._llm_mem[prev] = {"endpoint": self._val("llm_endpoint"),
                                   "model": self._val("llm_model")}
        if eng in self._llm_mem:
            mem = self._llm_mem[eng]
            dpg.set_value("llm_endpoint", mem["endpoint"] or LLM_DEFAULT_ENDPOINT[eng])
            dpg.set_value("llm_model", mem["model"])
            dpg.configure_item("llm_key", hint=(
                f"required, or set {LLM_KEY_ENV[eng]}" if eng == "anthropic"
                else "optional (not needed for LM Studio)"))
        self._engine_prev = eng
        self._update_translate_ui()

    def _update_translate_ui(self):
        if not dpg.does_item_exist("llm_engine"):
            return
        translating = self._val("task") == "translate"
        whisper_engine = self._engine() == "whisper"
        llm = translating and not whisper_engine
        # One language selector: with an LLM it is the target and Whisper
        # detects the spoken language; otherwise it is the spoken language.
        dpg.set_value("language_caption", "Translate to" if llm else "Language")
        by_time = self._send_per() == "time"
        dpg.configure_item("grp_lines", show=not by_time)
        dpg.configure_item("grp_seconds", show=by_time)
        dpg.configure_item("llm_engine", enabled=translating)
        for tag in ("llm_send_per", "llm_batch", "llm_seconds", "llm_endpoint",
                    "llm_model", "llm_fetch", "llm_key"):
            dpg.configure_item(tag, enabled=llm)
        # unloading only makes sense for a model running on this machine
        dpg.configure_item("llm_unload", enabled=llm and self._engine() == "openai")
        dpg.configure_item("llm_row2", show=llm)
        self._relayout()

    def _unload_enabled(self) -> bool:
        return self._engine() == "openai" and bool(dpg.get_value("llm_unload"))

    def fetch_models(self):
        eng = self._engine()
        if eng == "whisper":
            return
        client = self._make_client()
        dpg.configure_item("llm_fetch", label="...", enabled=False)

        def run():
            try:
                self.out_q.put(("models", (True, client.list_models())))
            except Exception as e:
                self.out_q.put(("models", (False, str(e))))
        threading.Thread(target=run, daemon=True).start()

    def _on_models(self, payload):
        ok, data = payload
        dpg.configure_item("llm_fetch", label="Fetch", enabled=self._llm_active())
        if not ok:
            hint = ("Check the API key and endpoint." if self._engine() == "anthropic"
                    else "Is LM Studio's server running? (Developer tab > Start Server)")
            self._toast("Could not list models", f"{data}\n\n{hint}")
        elif not data:
            self._toast("No models", "The server returned no models.\n"
                                     "In LM Studio, download or load a model first.")
        else:
            self._show_model_picker(data)

    def _show_model_picker(self, models: list[str]):
        tag = dpg.generate_uuid()
        vw = dpg.get_viewport_client_width()

        def pick(sender, app_data, user_data):
            dpg.set_value("llm_model", user_data)
            dpg.delete_item(tag)

        with dpg.window(label="Choose model", modal=True, tag=tag, width=470,
                        height=min(420, 120 + 24 * len(models)),
                        pos=(max(20, vw // 2 - 235), 120)):
            head = dpg.generate_uuid()
            dpg.add_text("Choose model", tag=head, color=PALETTES[self.theme]["title"])
            if self._fonts.get("title"):
                dpg.bind_item_font(head, self._fonts["title"])
            dpg.add_separator()
            for m in models:
                dpg.add_selectable(label=m, user_data=m, callback=pick)
            dpg.add_spacer(height=6)
            dpg.add_button(label="Cancel", width=120, callback=lambda: dpg.delete_item(tag))

    # ---- dynamic resize ------------------------------------------------ #
    def _relayout(self, *_):
        """Distribute vertical space among the cards every time the viewport
        is resized, so the window fills the screen and only the cards that
        truly overflow get a scrollbar.

        Config and Control are content-height (fixed minimums). Transcription
        Options gets a comfortable fixed share. Live Output absorbs whatever
        space is left, down to a sensible floor."""
        if not self._viewport_ready or not dpg.does_item_exist("card_output"):
            return
        avail = dpg.get_viewport_client_height()
        avail_w = dpg.get_viewport_client_width()

        # keep the theme toggle pinned right as the window widens
        if dpg.does_item_exist("title_spacer"):
            dpg.configure_item("title_spacer", width=max(40, avail_w - 320))

        # chrome that isn't a card: window padding (top+bottom), the title row,
        # the four header labels, and inter-item spacing. Measured empirically
        # from the style (window pad 11*2, item spacing ~6 each).
        header_h = FONT_SIZE_HEADER + 8
        title_row = FONT_SIZE_TITLE + 14
        win_pad = 11 * 2
        spacing = 6 * 11  # spacers/gaps between the stacked elements
        overhead = win_pad + title_row + spacing + header_h * 5
        slack = 8         # keeps the window scrollbar from flickering on

        config_h = self.MIN_CONFIG
        control_h = self.MIN_CONTROL
        # Options must show all its rows without clipping; give it a comfortable
        # fixed height (its content is ~10 stacked rows).
        options_h = 310
        translate_h = self.H_TRANSLATE_LLM if self._llm_active() else self.H_TRANSLATE

        remaining = (avail - overhead - config_h - control_h - options_h
                     - translate_h - slack)
        output_h = max(self.MIN_OUTPUT, remaining)

        dpg.configure_item("card_config", height=int(config_h))
        dpg.configure_item("card_options", height=int(options_h))
        dpg.configure_item("card_translate", height=int(translate_h))
        dpg.configure_item("card_control", height=int(control_h))
        dpg.configure_item("card_output", height=int(output_h))

    # =====================================================================
    #  Modal confirmation
    # =====================================================================
    def _modal(self, title: str, message: str, on_yes,
               yes_label="Continue", no_label="Cancel", info=False, danger=False):
        tag = dpg.generate_uuid()
        vw = dpg.get_viewport_client_width()
        with dpg.window(label=title, modal=True, no_resize=True, tag=tag,
                        width=470, pos=(max(20, vw // 2 - 235), 120)):
            head = dpg.generate_uuid()
            dpg.add_text(title, tag=head, color=PALETTES[self.theme]["title"])
            if self._fonts.get("title"):
                dpg.bind_item_font(head, self._fonts["title"])
            dpg.add_separator()
            dpg.add_spacer(height=3)
            for line in message.split("\n"):
                dpg.add_text(line, wrap=430)
            dpg.add_spacer(height=9)
            with dpg.group(horizontal=True):
                def yes_cb():
                    dpg.delete_item(tag)
                    if on_yes:
                        self._safe(on_yes)()
                if info:
                    b = dpg.add_button(label="OK", width=120, callback=yes_cb)
                    dpg.bind_item_theme(b, self._themes["btn_accent"])
                    if self._fonts.get("bold"):
                        dpg.bind_item_font(b, self._fonts["bold"])
                else:
                    b = dpg.add_button(label=yes_label, width=150, callback=yes_cb)
                    dpg.bind_item_theme(
                        b, self._themes["btn_exec" if danger else "btn_accent"])
                    if self._fonts.get("bold"):
                        dpg.bind_item_font(b, self._fonts["bold"])
                    dpg.add_button(label=no_label, width=120,
                                   callback=lambda: dpg.delete_item(tag))

    def _toast(self, title: str, message: str):
        self._modal(title, message, on_yes=None, info=True)

    def _safe(self, fn):
        """Run fn and surface any exception as a toast instead of letting
        DearPyGui swallow it silently (which looks like 'nothing happens')."""
        def wrapped(sender=None, app_data=None, user_data=None):
            try:
                fn()
            except Exception:
                tb = traceback.format_exc()
                print(tb, flush=True)  # still goes to console if one is attached
                self._toast("Unexpected error", tb[-1500:])
        return wrapped

    # =====================================================================
    #  File dialogs
    # =====================================================================
    def _start_dir_for(self, target_tag: str) -> str:
        """Directory a file/folder picker for this field should open in:
        the field's current value if it points somewhere real, else the
        last directory we picked from for this field, else the cwd."""
        current = self._val(target_tag)
        if current:
            p = Path(current).expanduser()
            if p.is_dir():
                return str(p)
            if p.exists():
                return str(p.parent)
            if p.parent.exists():
                return str(p.parent)
        last = self._last_dirs.get(target_tag)
        if last and Path(last).exists():
            return last
        return str(Path.cwd())

    def _remember_dir(self, target_tag: str, picked_path: str):
        p = Path(picked_path).expanduser()
        d = p if p.is_dir() else p.parent
        if d.exists():
            self._last_dirs[target_tag] = str(d)

    def _open_file(self, target_tag: str, media=False):
        tag = dpg.generate_uuid()

        def cb(_, app_data):
            sel = app_data.get("file_path_name") or ""
            if sel:
                # DearPyGui's file dialog can literally append the active
                # ".*" catch-all filter to the picked path when the file
                # itself has no extension (e.g. a Unix executable like
                # "whisper"). Strip that back off if it happened.
                if sel.endswith(".*") and not Path(sel).exists():
                    stripped = sel[:-2]
                    if Path(stripped).exists():
                        sel = stripped
                dpg.set_value(target_tag, sel)
                self._remember_dir(target_tag, sel)

        with dpg.file_dialog(directory_selector=False, show=True, modal=True,
                             callback=cb, tag=tag, width=640, height=440,
                             default_path=self._start_dir_for(target_tag)):
            if media:
                dpg.add_file_extension(
                    "Media{.wav,.mp3,.m4a,.flac,.ogg,.mkv,.mp4,.webm}")
            dpg.add_file_extension(".*")

    def _open_dir(self):
        tag = dpg.generate_uuid()

        def cb(_, app_data):
            sel = app_data.get("file_path_name") or app_data.get("current_path") or ""
            if sel:
                dpg.set_value("outdir", sel)
                self._remember_dir("outdir", sel)

        dpg.add_file_dialog(directory_selector=True, show=True, modal=True,
                            callback=cb, tag=tag, width=640, height=440,
                            default_path=self._start_dir_for("outdir"))

    def autodetect(self):
        candidates = []
        cwd = Path.cwd()
        for v in (cwd / ".venv", cwd / "venv"):
            for b in ("bin", "Scripts"):
                for name in ("whisper", "whisper.exe"):
                    if (p := v / b / name).exists():
                        candidates.append(p)
        if sys_path := shutil.which("whisper"):
            candidates.append(Path(sys_path))

        if candidates:
            dpg.set_value("exe", str(candidates[0]))
            msg = f"Found whisper at:\n{candidates[0]}"
            if len(candidates) > 1:
                msg += "\n\n(Other installations found; prioritised local venv.)"
            self._toast("Auto-detect", msg)
        else:
            self._toast("Auto-detect",
                        "Could not find 'whisper' in a local venv or on PATH.")

    # =====================================================================
    #  Value accessors
    # =====================================================================
    def _val(self, tag: str) -> str:
        return (dpg.get_value(tag) or "").strip()

    def _lang_code(self) -> str:
        return self._lang_by_label.get(self._val("language"), "auto")

    def _device_id(self) -> str:
        return self._device_by_label.get(self._val("device"), "cpu")

    def _formats(self) -> list[str]:
        fmt = self._val("format")
        return [f for f in self.OUTPUT_FORMATS if f != "all"] if fmt == "all" else [fmt]

    def _resolve_outdir(self) -> Path:
        if raw := self._val("outdir"):
            return Path(raw).expanduser()
        if audio := self._val("audio"):
            parent = Path(audio).expanduser().parent
            if parent.exists():
                return parent
        return self.DEFAULT_OUTPUT_DIR

    # =====================================================================
    #  Command building
    # =====================================================================
    def _clean_name(self, name: str) -> str:
        if not name:
            return ""
        for ext in self.STRIP_EXTS:
            if name.lower().endswith(f".{ext}"):
                return self._clean_name(name[: -len(ext) - 1])
        return name

    def build_command(self, dry_run=False):
        exe = self._val("exe") or "whisper"
        audio = self._val("audio")
        if not audio:
            return "[choose an input file]"
        if (p := Path(exe)).is_dir():
            for name in ("whisper", "whisper.exe"):
                if (p / name).exists():
                    exe = str(p / name)
                    break

        # With an LLM engine, Whisper keeps the original language; the LLM translates.
        task = "transcribe" if self._llm_active() else self._val("task")
        argv = [exe, audio, "--model", self._val("model"),
                "--task", task,
                "--output_dir", str(self._resolve_outdir()),
                "--device", self._device_id()]
        # With an LLM the Language field is the *target*: let Whisper detect
        # the spoken language (add --language to Extra CLI args to force it).
        if not self._llm_active() and (lang := self._lang_code()) != "auto":
            argv += ["--language", lang]
        if (fmt := self._val("format")) != "all":
            argv += ["--output_format", fmt]
        if extra := self._val("extra"):
            try:
                argv += shlex.split(extra)
            except ValueError:
                argv += extra.split()

        return " ".join(shlex.quote(x) for x in argv) if dry_run else argv

    def update_preview(self):
        cmd = self.build_command(dry_run=True)
        if self._llm_active() and not cmd.startswith("["):
            code, name = self._target()
            name = "(choose 'Translate to')" if code == "auto" else name
            per = (f"{self._seconds()} s" if self._send_per() == "time"
                   else f"{self._batch()} lines")
            cmd += (f"   ->  then translate to {name} via {self._make_client().label()}, "
                    f"{per} per request")
        dpg.set_value("preview", cmd)

    # =====================================================================
    #  VRAM
    # =====================================================================
    def _device_vram(self, device_id: str) -> Optional[float]:
        if not device_id.startswith("cuda"):
            return None
        try:
            idx = int(device_id.split(":")[1])
        except Exception:
            return None
        for gidx, _, total_gb in _nvidia_smi_gpus():
            if gidx == idx:
                return total_gb
        return None

    def _refresh_vram(self, *_):
        if not dpg.does_item_exist("vram_status"):
            return
        dev = self._device_id()
        req = model_vram_gb(self._val("model"))
        vram = self._device_vram(dev)
        p = PALETTES[self.theme]
        if not dev.startswith("cuda"):
            text, color = "No VRAM limit (CPU/MPS/XPU)", p["ok"]
        elif vram is None:
            text, color = "VRAM check unavailable", p["warn"]
        elif vram >= req:
            text, color = f"Sufficient · {vram:.1f} GB", p["ok"]
        elif req - vram <= 1:
            text, color = f"Borderline · {vram:.1f}/{req} GB", p["warn"]
        else:
            text, color = f"Insufficient · {vram:.1f}/{req} GB", p["bad"]
        dpg.configure_item("vram_status", default_value=text, color=color)

    # =====================================================================
    #  Execute flow
    # =====================================================================
    def on_execute(self):
        audio = self._val("audio")
        if not audio or not Path(audio).expanduser().exists():
            self._toast("Missing input",
                        "Please select an existing audio or video file.")
            return
        if self._llm_active():
            if self._lang_code() == "auto":
                self._toast("Choose a language",
                            "Pick the language to translate to in Transcription "
                            "Options > Translate to. Whisper detects the spoken "
                            "language by itself.")
                return
            if not self._val("llm_model"):
                self._toast("Choose a model",
                            "Enter a model id in the Translation card, or click Fetch "
                            "to pick one from the server.")
                return
            if self._engine() == "anthropic" and not self._api_key():
                self._toast("API key needed",
                            "Claude needs an Anthropic API key. Paste it in the "
                            "API key field or set the ANTHROPIC_API_KEY environment "
                            "variable before starting the app.")
                return
        self._save_settings()
        self.custom_name = self._clean_name(self._val("outname")) or None
        self._step_check_outdir()

    def _step_check_outdir(self):
        outdir = self._resolve_outdir()
        if outdir.exists():
            self._step_check_overwrite(outdir)
            return
        self._modal(
            "Create output folder?",
            f"This folder does not exist yet:\n\n{outdir}\n\nCreate it and continue?",
            on_yes=lambda: self._create_then_overwrite(outdir), yes_label="Create")

    def _create_then_overwrite(self, outdir: Path):
        try:
            outdir.mkdir(parents=True, exist_ok=True)
        except Exception as e:
            self._toast("Cannot create folder", str(e))
            return
        self._step_check_overwrite(outdir)

    def _step_check_overwrite(self, outdir: Path):
        base = self.custom_name or Path(self._val("audio")).expanduser().stem
        names = [f"{base}.{fmt}" for fmt in self._formats()]
        if self._llm_active():   # translated copies: <base>.<lang>.<fmt>
            code, _ = self._target()
            names += [f"{base}.{code}.{fmt}" for fmt in self._formats()]
        existing = [outdir / n for n in names if (outdir / n).exists()]
        if existing:
            listing = "\n".join(f"   •  {t.name}" for t in existing)
            self._modal(
                "File already exists",
                f"These file(s) already exist in:\n{outdir}\n\n{listing}\n\n"
                "Running now will OVERWRITE them. Continue?",
                on_yes=lambda: self._step_vram(outdir, base),
                yes_label="Overwrite", danger=True)
        else:
            self._step_vram(outdir, base)

    def _step_vram(self, outdir: Path, base: str):
        dev = self._device_id()
        if not dev.startswith("cuda"):
            self._step_summary(outdir, base)
            return
        req = model_vram_gb(self._val("model"))
        vram = self._device_vram(dev)
        if vram is None:
            self._modal(
                "GPU VRAM unknown",
                "Could not detect VRAM for the selected CUDA device.\n\n"
                "Proceeding may crash if memory is insufficient. Continue?",
                on_yes=lambda: self._step_summary(outdir, base))
        elif vram < req:
            self._modal(
                "Insufficient GPU memory",
                f"Your GPU has only {vram:.1f} GB VRAM, but '{self._val('model')}' "
                f"needs ~{req} GB.\nLikely to crash with out-of-memory.\n\nExecute anyway?",
                on_yes=lambda: self._step_summary(outdir, base),
                yes_label="Execute anyway", danger=True)
        else:
            self._step_summary(outdir, base)

    def _step_summary(self, outdir: Path, base: str):
        argv = self.build_command(dry_run=False)
        if isinstance(argv, str):
            self._toast("Invalid command", argv)
            return
        if stdbuf := shutil.which("stdbuf"):
            argv = [stdbuf, "-oL", "-eL"] + argv
        self.update_preview()

        # Snapshot everything the post-processing step needs, so editing the
        # form while Whisper runs can't change what happens afterwards.
        job = {"outdir": outdir, "base": base, "formats": self._formats(),
               "llm": self._llm_active(),
               "drop_wordless": bool(dpg.get_value("drop_wordless"))}
        if job["llm"]:
            code, name = self._target()
            by_time = self._send_per() == "time"
            job.update(client=self._make_client(), target_code=code,
                       target_name=name, batch=self._batch(),
                       seconds=self._seconds() if by_time else 0,
                       unload=self._unload_enabled())
            per = (f"{job['seconds']} s of audio" if by_time else f"{job['batch']} lines")
            task_line = (f"translate to {name}\n"
                         f"            Whisper transcribes, then {job['client'].label()} translates\n"
                         f"            Sending {per} per request")
            if job["unload"]:
                task_line += "\n            The model is unloaded afterwards"
            extra_line = f"Translated: {base}.{code}.<format>\n"
            lang_line = "detected by Whisper"
        elif self._val("task") == "translate":
            task_line, extra_line = "translate to English (Whisper built-in)", ""
            lang_line = language_label(self._lang_code())
        else:
            task_line, extra_line = "transcribe", ""
            lang_line = language_label(self._lang_code())

        summary = (
            f"Input:      {Path(self._val('audio')).name}\n"
            f"Task:       {task_line}\n"
            f"Model:      {self._val('model')}\n"
            f"Spoken:     {lang_line}\n"
            f"Device:     {self._val('device')}\n"
            f"Format:     {self._val('format')}\n"
            f"Output to:  {outdir}\n"
            f"Filename:   {base}.<format>\n"
            f"{extra_line}\nStart now?")
        self._modal("Confirm execution", summary,
                    on_yes=lambda: self._launch(argv, job), yes_label="Start")

    def _set_running(self, running: bool):
        dpg.configure_item("run_btn", enabled=not running)
        dpg.configure_item("stop_btn", enabled=running)

    def _launch(self, argv, job: dict):
        self._job = job
        self.log_clean, self.log_warnings, self.live_buf = [], [], []
        self._partial = ""
        dpg.set_value("live", "")
        self._set_running(True)
        self.worker = ProcessWorker(argv, self.out_q)
        self.worker.start()

    def on_stop(self):
        if self.worker:
            self.worker.stop()
            self._append_live("[Process termination requested]\n")
            dpg.configure_item("stop_btn", enabled=False)
        elif self.llm_worker:
            self.llm_worker.stop()
            self._append_live(
                "[LLM] Stop requested; unloading the model...\n" if self.llm_worker.unload_when_done
                else "[LLM] Stop requested; finishing the current request...\n")
            dpg.configure_item("stop_btn", enabled=False)

    # =====================================================================
    #  Per-frame queue drain + live log
    # =====================================================================
    def _on_frame(self):
        handlers = {"text": self._append_live, "done": self._on_finished,
                    "llm_done": self._on_llm_finished, "models": self._on_models}
        try:
            while True:
                kind, payload = self.out_q.get_nowait()
                handlers[kind](payload)
        except queue.Empty:
            pass
        except Exception:
            # never let one bad message stop the log from updating
            self._toast("Unexpected error", traceback.format_exc()[-1500:])
        finally:
            dpg.set_frame_callback(dpg.get_frame_count() + 1, self._on_frame)

    def _append_live(self, text: str, flush: bool = False):
        """Whisper's output arrives in fixed-size chunks that can end in the
        middle of a line, so the unfinished tail is held back until the rest
        arrives. (Otherwise a split '[33:44.880 --> 33:4' + '5.880] ...' line
        loses its timestamp.)"""
        text = self._partial + text
        lines = text.splitlines(keepends=True)
        self._partial = ""
        if lines and not lines[-1].endswith(("\n", "\r")) and not flush:
            self._partial = lines.pop()
        wrote = False
        hide_wordless = self._job.get("drop_wordless", False)
        for line in lines:
            if any(k in line for k in self.WARNING_KEYWORDS):
                self.log_warnings.append(line.strip())
                continue
            self.log_clean.append(line.strip())
            # "[02:18:42.760 --> 02:18:43.760]  ***" -> not shown when "Remove ***" is on
            m = re.match(r"\s*\[[^\]]*-->[^\]]*\]\s*(.*)", line)
            if hide_wordless and m and not _needs_translation(m.group(1)):
                continue
            self.live_buf.append(line)
            wrote = True
        if wrote:
            buf = "".join(self.live_buf)
            if len(buf) > self.MAX_LOG_CHARS:
                buf = buf[-self.MAX_LOG_CHARS:]
                nl = buf.find("\n")          # don't start the log mid-line
                if nl != -1:
                    buf = buf[nl + 1:]
                self.live_buf = [buf]
            dpg.set_value("live", buf)

    def _remove_wordless_lines(self):
        job = self._job
        done = []
        for fmt in job["formats"]:
            path = job["outdir"] / f"{job['base']}.{fmt}"
            if not path.exists():
                continue
            try:
                n = remove_wordless(path)
            except Exception as e:
                self._append_live(f"[Cleanup] Could not clean {path.name}: {e}\n")
                continue
            if n:
                done.append(f"{n} from {path.name}")
        if done:
            self._append_live(f"[Cleanup] Removed lines without words (***, ...): "
                              f"{', '.join(done)}\n")

    def _on_finished(self, code: int):
        self._append_live("", flush=True)          # last line may lack a newline
        self._append_live(f"\n[Process finished with exit code {code}]\n")
        self.worker = None
        if code != 0:
            self._set_running(False)
            tail = "".join(self.live_buf)[-800:]
            self._toast("Error", f"Process failed (exit code {code}).\n\nLast output:\n{tail}")
            return
        if self.custom_name:
            self._rename_outputs()
        if self._job.get("drop_wordless"):
            self._remove_wordless_lines()
        if self._job.get("llm"):
            self._start_llm()          # buttons stay in "running" state
            return
        self._set_running(False)
        self._toast_done("Transcription finished successfully.")

    def _toast_done(self, msg: str):
        if self.log_warnings:
            msg += (f"\n\n{len(self.log_warnings)} warning line(s) were hidden from the log. "
                    "Copy to Clipboard copies only the clean transcript.")
        self._toast("Done", msg)

    def _source_language_name(self) -> Optional[str]:
        """Spoken language for the LLM prompt. The Language field is the
        target during LLM translation, so use what Whisper detected, or a
        --language given in Extra CLI args."""
        if m := re.search(r"--language[=\s]+(\S+)", self._val("extra")):
            code = m.group(1).lower()
            return LANGUAGES.get(code, code).title()
        for ln in self.log_clean:                     # Whisper prints this
            if m := re.search(r"Detected language:\s*(.+)", ln):
                return m.group(1).strip()
        return None

    def _start_llm(self):
        job = self._job
        files = [job["outdir"] / f"{job['base']}.{fmt}" for fmt in job["formats"]]
        files = [f for f in files if f.exists()]
        if not files:
            self._set_running(False)
            self._toast("Nothing to translate",
                        "Whisper finished, but its output files were not found in\n"
                        f"{job['outdir']}")
            return
        source = self._source_language_name()
        if source and source.strip().lower() == job["target_name"].lower():
            # Already in the target language: the transcript is the result.
            self._append_live(f"[LLM] The audio is already in {job['target_name']}; "
                              f"nothing to translate.\n")
            self._set_running(False)
            self._toast_done(f"Transcription finished successfully.\n\n"
                             f"Whisper detected {source}, the same as 'Translate to', "
                             f"so no translation was needed.")
            return
        self.llm_worker = LLMTranslateWorker(
            job["client"], files, job["target_name"], job["target_code"],
            source, job["batch"], self.out_q,
            unload=job.get("unload", False), seconds=job.get("seconds", 0),
            log_timeline=timeline_from_log(self.log_clean))
        dpg.configure_item("stop_btn", enabled=True)
        self.llm_worker.start()

    def _on_llm_finished(self, payload):
        ok, info = payload
        self.llm_worker = None
        self._set_running(False)
        if not ok:
            self._append_live(f"[LLM] {info}\n")
            self._toast("Translation failed",
                        f"{info}\n\nThe original transcript files were kept.")
            return
        written, failed = info
        self._append_live(f"[LLM] Wrote: {', '.join(p.name for p in written)}\n")
        listing = "\n".join(f"   •  {p.name}" for p in written)
        msg = f"Transcription and translation finished.\n\nTranslated files:\n{listing}"
        if failed:
            msg += f"\n\n{failed} segment(s) could not be translated and were left as-is."
        self._toast_done(msg)

    def _rename_outputs(self):
        audio = Path(self._val("audio")).expanduser()
        outdir = self._resolve_outdir()
        if not self.custom_name or not audio.exists():
            return
        renamed = []
        for fmt in self._formats():
            src = outdir / f"{audio.stem}.{fmt}"
            dst = outdir / f"{self.custom_name}.{fmt}"
            if src.exists():
                try:
                    if dst.exists() and src != dst:
                        dst.unlink()
                    src.rename(dst)
                    renamed.append(dst.name)
                except Exception as e:
                    self._append_live(f"\n[WARNING: failed to rename {src.name}: {e}]\n")
        if renamed:
            self._append_live(f"\n[Renamed output files: {', '.join(renamed)}]\n")

    # =====================================================================
    #  Log helpers
    # =====================================================================
    def clear_log(self):
        self.live_buf = []
        dpg.set_value("live", "")

    def copy_clipboard(self):
        hide = self._job.get("drop_wordless", False)
        clean = [ln for ln in self.log_clean
                 if not ln.startswith(("[Process finished with exit code",
                                       "[Renamed output files", "[LLM]", "[Cleanup]"))
                 and not (hide and (m := re.match(r"\[[^\]]*-->[^\]]*\]\s*(.*)", ln))
                          and not _needs_translation(m.group(1)))]
        try:
            dpg.set_clipboard_text("\n".join(clean))
            self._toast("Copied", "Transcript copied to clipboard (warnings excluded).")
        except Exception:
            self._toast("Copy failed", "Clipboard is unavailable in this environment.")

    # =====================================================================
    #  Settings
    # =====================================================================
    def _load_settings(self):
        if not self.SETTINGS_PATH.exists():
            return
        cp = configparser.ConfigParser()
        try:
            cp.read(self.SETTINGS_PATH)
        except Exception:
            return
        s = cp["whisper"] if cp.has_section("whisper") else {}
        for tag in ("exe", "audio", "outdir", "outname", "extra"):
            if s.get(tag):
                dpg.set_value(tag, s[tag])
        if s.get("task") in self.TASKS:
            dpg.set_value("task", s["task"])
        if s.get("format") in self.OUTPUT_FORMATS:
            dpg.set_value("format", s["format"])
        if s.get("model") in self.models:
            dpg.set_value("model", s["model"])
        if s.get("language", "auto") in self.languages:
            dpg.set_value("language", language_label(s.get("language", "auto")))
        if s.get("device") in self.device_labels:
            dpg.set_value("device", s["device"])
        if s.get("theme") in PALETTES:
            self.theme = s["theme"]
        dpg.set_value("drop_wordless", s.get("drop_wordless", "yes") != "no")
        if cp.has_section("last_dirs"):
            for key, val in cp["last_dirs"].items():
                if val and Path(val).exists():
                    self._last_dirs[key] = val
        if cp.has_section("llm"):
            l = cp["llm"]
            for prov in self._llm_mem:
                self._llm_mem[prov] = {
                    "endpoint": l.get(f"{prov}_endpoint", LLM_DEFAULT_ENDPOINT[prov]),
                    "model": l.get(f"{prov}_model", LLM_DEFAULT_MODEL[prov])}
            if l.get("engine") in LLM_ENGINES:
                dpg.set_value("llm_engine", LLM_ENGINES[l["engine"]])
            try:
                dpg.set_value("llm_batch", max(1, min(200, int(l.get("batch", 25)))))
                dpg.set_value("llm_seconds", max(1, min(3600, int(l.get("seconds", 60)))))
            except ValueError:
                pass
            mode = l.get("send_per", "lines")
            for label, key in self.SEND_PER.items():
                if key == mode:
                    dpg.set_value("llm_send_per", label)
            dpg.set_value("llm_unload", l.get("unload", "yes") != "no")
        # fill endpoint/model/key hint for the restored engine
        self._engine_prev = "whisper"
        self._on_engine_change()

    def _save_settings(self):
        cp = configparser.ConfigParser()
        cp["whisper"] = {
            "exe": self._val("exe"), "audio": self._val("audio"),
            "outdir": self._val("outdir"), "outname": self._val("outname"),
            "extra": self._val("extra"),
            "task": self._val("task"), "format": self._val("format"),
            "model": self._val("model"), "language": self._lang_code(),
            "device": self._val("device"), "theme": self.theme,
            "drop_wordless": "yes" if dpg.get_value("drop_wordless") else "no",
        }
        if self._last_dirs:
            cp["last_dirs"] = self._last_dirs
        eng = self._engine()
        if eng in self._llm_mem:
            self._llm_mem[eng] = {"endpoint": self._val("llm_endpoint"),
                                  "model": self._val("llm_model")}
        # The API key is intentionally NOT written to disk.
        llm = {"engine": eng, "batch": str(self._batch()),
               "send_per": self._send_per(), "seconds": str(self._seconds()),
               "unload": "yes" if dpg.get_value("llm_unload") else "no"}
        for prov, mem in self._llm_mem.items():
            llm[f"{prov}_endpoint"] = mem["endpoint"]
            llm[f"{prov}_model"] = mem["model"]
        cp["llm"] = llm
        try:
            self.SETTINGS_PATH.parent.mkdir(parents=True, exist_ok=True)
            with open(self.SETTINGS_PATH, "w") as fh:
                cp.write(fh)
        except Exception:
            pass


def main():
    app = WhisperDPG()
    app.build()
    try:
        while dpg.is_dearpygui_running():
            dpg.render_dearpygui_frame()
    finally:
        app._save_settings()
        if app.worker:
            app.worker.stop()
        if app.llm_worker:
            app.llm_worker.stop()
        dpg.destroy_context()


if __name__ == "__main__":
    main()
