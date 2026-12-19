# The settings: what the window stores, how it is saved and loaded, and the
# command line each engine is given. No UI.
from __future__ import annotations

import configparser
import shlex
import sys
from dataclasses import dataclass, field
from pathlib import Path

from whisper_ui import apikeys
from whisper_ui import llm_translate as lt
from whisper_ui import whisper_info
from whisper_ui.engines import find_cpp, find_whisper, model_vram_gb
from whisper_ui.tables import ENGINES, OUTPUT_FORMATS, SEND_PER

SETTINGS_PATH = Path.home() / ".config" / "whisper-gui" / "settings.ini"
DEFAULT_OUTPUT_DIR = Path.home() / "Whisper-Transcripts"
SAVED_KEYS = ("exe", "audio", "outdir", "outname", "extra", "task", "format", "model",
              "language", "device", "temperature", "beam_size", "best_of", "patience",
              "prompt", "threads", "engine", "model_dir", "fw_model", "fw_compute",
              "cpp_exe", "cpp_model", "srv_endpoint", "srv_model", "file_dialog")
SAVED_FLAGS = ("adv", "word_ts", "fp16", "cond_prev", "verbose", "drop_wordless", "remember_key")
RUNNER = Path(__file__).resolve().parent / "transcribe_runner.py"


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
