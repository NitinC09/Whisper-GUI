# The Settings page.
from __future__ import annotations

import flet as ft

from whisper_ui.engines import find_whisper
from whisper_ui.theme import MUTED


class SettingsView:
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
