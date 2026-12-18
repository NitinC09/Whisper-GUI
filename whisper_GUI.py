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

from whisper_ui.theme import NARROW

import argparse
import asyncio
import os
import re
import secrets
import shutil
import sys
from pathlib import Path
from typing import Optional

import bootstrap

# before the first third-party import: on a fresh clone nothing is installed yet
if __name__ == "__main__":
    bootstrap.ensure(__file__)

import flet as ft

from whisper_ui.config import Cfg, load_settings, save_settings
from whisper_ui.engines import (
    device_vram, discover_devices, discover_languages, discover_models, fw_available, may_have_xpu,
    probe_xpu)
from whisper_ui.process import STAMPED, Bridge, Log, ProcessWorker
from whisper_ui.widgets import Widgets
from whisper_ui.dialogs import Dialogs
from whisper_ui.view_input import InputView
from whisper_ui.view_export import ExportView
from whisper_ui.view_advanced import AdvancedView
from whisper_ui.view_settings import SettingsView
from whisper_ui.view_model import ModelView
from whisper_ui.tables import SECTIONS, STRIP_EXTS, SUBTITLES
from whisper_ui.theme import ACCENT, BG, GAP, LINE, MUTED, SELECTED, SIDE, TEXT

import llm_translate as lt
import whisper_info


class App(Widgets, Dialogs, InputView, ExportView, AdvancedView, SettingsView, ModelView):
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
            job["batch"], Bridge(self._emit), unload=job["unload"],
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
