# The Input page.
from __future__ import annotations

from pathlib import Path

import flet as ft

from whisper_ui.theme import MUTED, TEXT


class InputView:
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
