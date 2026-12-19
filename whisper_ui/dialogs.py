# Messages, confirmations and the file pickers.
from __future__ import annotations

import asyncio
from pathlib import Path
import sys
from typing import Optional

import flet as ft

from whisper_ui import filebrowser
from whisper_ui import fileportal
from whisper_ui.tables import MEDIA_EXTS, MEDIA_FILTER, MODEL_GGML


class Dialogs:
    # a warning stays until closed; the app keeps working
    def _warn(self, msg: str):
        self.page.show_dialog(ft.SnackBar(ft.Text(msg), duration=60000, show_close_icon=True,
                                          bgcolor="#5a3d00"))

    def _toast(self, msg: str):
        self.page.show_dialog(ft.SnackBar(ft.Text(msg), duration=5000))

    async def _confirm(self, title: str, message: str) -> bool:
        fut: asyncio.Future = self.loop.create_future()
        def answer(v):
            if not fut.done():
                fut.set_result(v)
            self.page.pop_dialog()
        self.page.show_dialog(ft.AlertDialog(
            modal=True, title=ft.Text(title), content=ft.Text(message),
            actions=[ft.TextButton("Cancel", on_click=lambda _: answer(False)),
                     ft.FilledButton("Continue", on_click=lambda _: answer(True))]))
        return await fut

    # ----- file picking -----
    def _start_dir(self, key: str) -> Optional[str]:
        cur = getattr(self.cfg, key, "")
        if cur:
            p = Path(cur).expanduser()
            for cand in (p, p.parent):
                if cand.is_dir():
                    return str(cand)
        last = self.cfg.last_dirs.get(key)
        return last if last and Path(last).exists() else None

    async def _dialog(self, title, directory, start, filters, exts):
        if self.cfg.file_dialog == "native":
            try:
                # the portal first: it is the desktop's own dialog on Linux
                return await fileportal.pick(title, directory=directory, start=start,
                                             filters=filters)
            except fileportal.Unavailable:
                pass
            try:
                if directory:
                    return await self.picker.get_directory_path(
                        dialog_title=title, initial_directory=start)
                files = await self.picker.pick_files(
                    dialog_title=title, initial_directory=start,
                    file_type=ft.FilePickerFileType.CUSTOM if exts else ft.FilePickerFileType.ANY,
                    allowed_extensions=exts)
                return files[0].path if files else None
            except Exception as e:
                # Flet's picker uses the same portal, so on a desktop without a
                # FileChooser both fail; the built-in browser still works
                print(f"File dialog failed: {e}", file=sys.stderr)
                self._warn("The system file dialog is not available, so the built-in "
                           "browser was used instead.")
        return await filebrowser.pick(self.page, title, directory=directory,
                                      start=start, exts=exts)

    async def pick_path(self, key: str, *, directory=False, media=False, kind=""):
        # a browser can't hand the server a real path, so web mode stays typed
        if self.page.web:
            self._toast("Type the path as seen from the machine running the app.")
            return
        path = await self._dialog("Choose a folder" if directory else "Choose a file",
                                  directory, self._start_dir(key),
                                  MEDIA_FILTER if media else MODEL_GGML if kind == "ggml" else None,
                                  MEDIA_EXTS if media else ["bin", "gguf"] if kind == "ggml" else None)
        if not path:
            return
        setattr(self.cfg, key, path)
        self.cfg.last_dirs[key] = path if directory else str(Path(path).parent)
        if key in self.fields:
            self.fields[key].value = path
        if key == "model_dir":
            self._show()
            return
        self._refresh_summary()
        self.page.update()
