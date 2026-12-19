# The application: state and start-up, put together from the page and helper mixins.
from __future__ import annotations

import asyncio
from typing import Optional

import flet as ft

from whisper_ui import llm_translate as lt
from whisper_ui.config import Cfg, load_settings, save_settings
from whisper_ui.dialogs import Dialogs
from whisper_ui.engines import (
    discover_devices, discover_languages, discover_models, may_have_xpu, probe_xpu)
from whisper_ui.process import Log, ProcessWorker
from whisper_ui.run import Runner
from whisper_ui.shell import Shell
from whisper_ui.view_advanced import AdvancedView
from whisper_ui.view_export import ExportView
from whisper_ui.view_input import InputView
from whisper_ui.view_model import ModelView
from whisper_ui.view_settings import SettingsView
from whisper_ui.widgets import Widgets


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
