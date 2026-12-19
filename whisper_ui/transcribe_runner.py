#!/usr/bin/env python3
# Transcribes with faster-whisper, whisper.cpp or an OpenAI-compatible server
# and writes the same files as the whisper CLI, so the GUI treats every engine
# alike. It runs as its own process: Stop works, and no model ever loads
# inside the GUI (a CUDA context there would keep VRAM from the run).
# Output goes to stdout in whisper's verbose format ("[00:00.000 --> ...]  text").
from __future__ import annotations

import argparse
import io
import json
import os
import re
import shutil
import signal
import subprocess
import sys
import tempfile
import urllib.error
import urllib.request
import uuid
from pathlib import Path

# run by path, so put the project folder on the path to find the package
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from whisper_ui import apikeys  # noqa: E402

FORMATS = ("txt", "vtt", "srt", "tsv", "json")


def stamp(t: float) -> str:
    m, s = divmod(t, 60)
    h, m = divmod(int(m), 60)
    return f"{h:02d}:{m:02d}:{s:06.3f}" if h else f"{m:02d}:{s:06.3f}"


def say_segment(seg: dict):
    print(f"[{stamp(seg['start'])} --> {stamp(seg['end'])}]  {seg['text'].strip()}", flush=True)


def say_language(code: str):
    # the GUI looks for this line to know what was spoken
    try:
        from whisper.tokenizer import LANGUAGES
        name = LANGUAGES.get(code, code).title()
    except Exception:
        name = code
    print(f"Detected language: {name}", flush=True)


def write_files(result: dict, audio: Path, outdir: Path, formats: list[str], options: dict):
    # whisper's own writers, so the files match the CLI's exactly
    from whisper.utils import get_writer
    outdir.mkdir(parents=True, exist_ok=True)
    for fmt in formats:
        get_writer(fmt, str(outdir))(result, str(audio), options)
    print(f"[Wrote {', '.join(f'{audio.stem}.{f}' for f in formats)}]", flush=True)


# ---------------------------------------------------------------- faster-whisper
def run_faster(a, audio: Path):
    try:
        from faster_whisper import WhisperModel
    except ImportError:
        sys.exit("faster-whisper is not installed. Install it with: uv sync --extra faster")
    dev, idx = "cpu", 0
    if a.device.startswith("cuda"):
        dev, _, i = a.device.partition(":")
        idx = int(i or 0)
    elif a.device != "cpu":
        print(f"[faster-whisper cannot use {a.device}; running on the CPU]", flush=True)
    compute = a.compute_type if a.compute_type != "auto" else ("float16" if dev == "cuda" else "int8")
    print(f"[Loading {a.model} on {dev} ({compute})]", flush=True)
    model = WhisperModel(a.model, device=dev, device_index=idx, compute_type=compute,
                         download_root=a.model_dir or None)
    kw = {"task": a.task, "word_timestamps": a.word_timestamps,
          "condition_on_previous_text": not a.no_condition}
    if a.language != "auto":
        kw["language"] = a.language
    if a.prompt:
        kw["initial_prompt"] = a.prompt
    for key in ("temperature", "beam_size", "best_of", "patience"):
        if (v := getattr(a, key)) not in (None, ""):
            kw[key] = float(v) if key in ("temperature", "patience") else int(v)
    try:
        segments, info = model.transcribe(str(audio), **kw)
    except TypeError:
        # faster-whisper's own decoder (PyAV) breaks with PyAV 19; decode with
        # Whisper's ffmpeg loader instead
        from whisper.audio import load_audio
        segments, info = model.transcribe(load_audio(str(audio)), **kw)
    say_language(info.language)
    out = []
    for s in segments:
        seg = {"id": len(out), "start": s.start, "end": s.end, "text": s.text}
        if s.words:
            seg["words"] = [{"word": w.word, "start": w.start, "end": w.end,
                             "probability": w.probability} for w in s.words]
        out.append(seg)
        say_segment(seg)
        if info.duration:
            print(f"progress = {min(100, int(100 * s.end / info.duration))}%", flush=True)
    return {"text": "".join(s["text"] for s in out), "segments": out,
            "language": info.language}


# ---------------------------------------------------------------- whisper.cpp
def run_cpp(a, audio: Path):
    exe = shutil.which(a.cpp_exe) or a.cpp_exe
    if not Path(exe).exists() and not shutil.which(exe):
        sys.exit(f"whisper.cpp not found: {a.cpp_exe}")
    if not Path(a.model).is_file():
        sys.exit(f"whisper.cpp model file not found: {a.model}")
    if not shutil.which("ffmpeg"):
        sys.exit("ffmpeg is needed to prepare the audio for whisper.cpp")
    with tempfile.TemporaryDirectory() as tmp:
        wav, base = Path(tmp) / "in.wav", Path(tmp) / "out"
        print("[Converting the audio to 16 kHz mono WAV]", flush=True)
        r = subprocess.run(["ffmpeg", "-nostdin", "-loglevel", "error", "-y", "-i", str(audio),
                            "-ar", "16000", "-ac", "1", "-c:a", "pcm_s16le", str(wav)])
        if r.returncode:
            sys.exit("ffmpeg could not read the input file")
        cmd = [exe, "-m", a.model, "-f", str(wav), "-oj", "-of", str(base), "-pp",
               "-l", a.language]
        if a.task == "translate":
            cmd.append("-tr")
        if a.threads:
            cmd += ["-t", str(a.threads)]
        if a.prompt:
            cmd += ["--prompt", a.prompt]
        if a.word_timestamps:
            cmd += ["-ml", "1", "-sow"]
        proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                text=True, bufsize=1)
        try:
            for line in proc.stdout:
                print(line.rstrip("\n"), flush=True)
            if proc.wait():
                sys.exit(proc.returncode)
        finally:
            # a Stop must not leave whisper.cpp running; the temp folder is removed after this
            if proc.poll() is None:
                proc.kill()
                proc.wait()
        data = json.loads(base.with_suffix(".json").read_text(encoding="utf-8"))
    segments = []
    for i, t in enumerate(data.get("transcription", [])):
        off = t.get("offsets", {})
        segments.append({"id": i, "start": off.get("from", 0) / 1000,
                         "end": off.get("to", 0) / 1000, "text": t.get("text", "")})
    lang = (data.get("result") or {}).get("language", "")
    if lang:
        say_language(lang)
    return {"text": "".join(s["text"] for s in segments), "segments": segments,
            "language": lang}


# ---------------------------------------------------------------- server
class Multipart:
    # streams the file instead of loading it whole into memory
    def __init__(self, fields: dict, name: str, path: Path):
        self.boundary = uuid.uuid4().hex
        b = self.boundary
        head = "".join(f'--{b}\r\nContent-Disposition: form-data; name="{k}"\r\n\r\n{v}\r\n'
                       for k, v in fields.items())
        # the name goes into a header: no quotes, line breaks or non-ASCII
        safe = re.sub(r"[^A-Za-z0-9._ -]", "_", path.name) or "audio"
        head += (f'--{b}\r\nContent-Disposition: form-data; name="{name}"; '
                 f'filename="{safe}"\r\nContent-Type: application/octet-stream\r\n\r\n')
        tail = f"\r\n--{b}--\r\n".encode()
        self._parts = [io.BytesIO(head.encode()), path.open("rb"), io.BytesIO(tail)]
        self.length = len(head.encode()) + path.stat().st_size + len(tail)

    def read(self, n=-1):
        while self._parts:
            chunk = self._parts[0].read(n)
            if chunk:
                return chunk
            self._parts.pop(0).close()
        return b""

    def close(self):
        for p in self._parts:
            p.close()


def _post(url: str, fields: dict, audio: Path, key: str):
    body = Multipart(fields, "file", audio)
    req = urllib.request.Request(
        url, data=body, method="POST",
        headers={"Content-Type": f"multipart/form-data; boundary={body.boundary}",
                 "Content-Length": str(body.length),
                 **({"Authorization": f"Bearer {key}"} if key else {})})
    try:
        with apikeys.open_url(req, 3600) as resp:
            return resp.read().decode("utf-8")
    except urllib.error.HTTPError as e:
        raise RuntimeError(f"HTTP {e.code}: {e.read().decode('utf-8', 'replace')[:300]}") from None
    except urllib.error.URLError as e:
        raise RuntimeError(f"Cannot reach {url}: {e.reason}") from None
    finally:
        body.close()


def run_server(a, audio: Path):
    ep = a.endpoint.rstrip("/")
    if not ep.endswith("/v1") and "/v1/" not in ep:
        ep += "/v1"
    url = f"{ep}/audio/{'translations' if a.task == 'translate' else 'transcriptions'}"
    key = os.environ.get("WGUI_API_KEY", "")
    fields = {"model": a.model, "response_format": "verbose_json"}
    if a.language != "auto" and a.task != "translate":
        fields["language"] = a.language
    if a.prompt:
        fields["prompt"] = a.prompt
    if a.temperature not in (None, ""):
        fields["temperature"] = a.temperature
    print(f"[Uploading {audio.name} to {ep}; this can take a while]", flush=True)
    data = json.loads(_post(url, fields, audio, key))
    segs = data.get("segments") or []
    if not segs:
        # a server without segments only returns the text; keep it as one block
        segs = [{"start": 0.0, "end": float(data.get("duration") or 0.0),
                 "text": data.get("text", "")}]
        print("[The server returned no timestamps; the whole text is one segment]", flush=True)
    out = []
    for i, s in enumerate(segs):
        seg = {"id": i, "start": float(s.get("start", 0)), "end": float(s.get("end", 0)),
               "text": s.get("text", "")}
        out.append(seg)
        say_segment(seg)
    lang = data.get("language", "")
    if lang:
        say_language(lang)
    return {"text": data.get("text") or "".join(s["text"] for s in out),
            "segments": out, "language": lang}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--backend", required=True, choices=["faster", "cpp", "server"])
    p.add_argument("--audio", required=True)
    p.add_argument("--outdir", required=True)
    p.add_argument("--formats", default="txt")
    p.add_argument("--model", default="")
    p.add_argument("--model-dir", default="")
    p.add_argument("--device", default="cpu")
    p.add_argument("--language", default="auto")
    p.add_argument("--task", default="transcribe")
    p.add_argument("--compute-type", default="auto")
    p.add_argument("--cpp-exe", default="whisper-cli")
    p.add_argument("--endpoint", default="http://localhost:8080/v1")
    p.add_argument("--threads", default="")
    p.add_argument("--prompt", default="")
    p.add_argument("--temperature", default="")
    p.add_argument("--beam-size", dest="beam_size", default="")
    p.add_argument("--best-of", dest="best_of", default="")
    p.add_argument("--patience", default="")
    p.add_argument("--word-timestamps", dest="word_timestamps", action="store_true")
    p.add_argument("--no-condition", action="store_true")
    a = p.parse_args()
    # Stop sends SIGTERM; exiting normally lets the temporary files be cleaned up
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(143))
    audio, formats = Path(a.audio), [f for f in a.formats.split(",") if f in FORMATS]
    try:
        run = {"faster": run_faster, "cpp": run_cpp, "server": run_server}[a.backend]
        result = run(a, audio)
        write_files(result, audio, Path(a.outdir), formats or ["txt"],
                    {"highlight_words": False})
    except (RuntimeError, OSError) as e:
        sys.exit(str(e))


if __name__ == "__main__":
    main()
