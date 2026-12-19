# LLM translation, taken from the earlier Dear PyGui version of the app (standard
# library only, no UI code). Whisper's own translate only goes to English;
# with an LLM engine Whisper transcribes and the LLM translates the files.
from __future__ import annotations

import copy
import json
import queue
import re
import socket
import threading
import urllib.error
import urllib.request
from pathlib import Path
from typing import Callable, List, Optional, Tuple

from whisper_ui import apikeys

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
        with apikeys.open_url(req, timeout) as resp:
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
            with apikeys.open_url(req, self.timeout) as resp:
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
