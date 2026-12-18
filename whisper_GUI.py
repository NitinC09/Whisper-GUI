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
import os
import secrets
import sys
from typing import Optional

import bootstrap

# before the first third-party import: on a fresh clone nothing is installed yet
if __name__ == "__main__":
    bootstrap.ensure(__file__)

import flet as ft

from whisper_ui.config import Cfg, load_settings, save_settings
from whisper_ui.engines import (
    discover_devices, discover_languages, discover_models, may_have_xpu, probe_xpu)
from whisper_ui.process import Log, ProcessWorker
from whisper_ui.widgets import Widgets
from whisper_ui.dialogs import Dialogs
from whisper_ui.view_input import InputView
from whisper_ui.view_export import ExportView
from whisper_ui.view_advanced import AdvancedView
from whisper_ui.view_settings import SettingsView
from whisper_ui.view_model import ModelView
from whisper_ui.shell import Shell
from whisper_ui.run import Runner
from whisper_ui.theme import BG, GAP, MUTED

import llm_translate as lt


class App(Widgets, Dialogs, InputView, ExportView, AdvancedView, SettingsView, ModelView, Shell, Runner):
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
