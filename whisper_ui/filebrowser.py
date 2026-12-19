# A file and folder browser drawn by the app itself, so it looks and works the
# same on Linux, Windows and macOS, with no desktop portal or toolkit needed.
from __future__ import annotations

import asyncio
import os
import string
import sys
from pathlib import Path
from typing import Optional

import flet as ft

ACCENT = "#4fd1a5"
MUTED = "#98a0ac"
LIMIT = 3000   # a huge folder would make the list slow to build


def _size(n: int) -> str:
    for unit in ("B", "KB", "MB", "GB"):
        if n < 1024 or unit == "GB":
            return f"{n:.0f} {unit}" if unit == "B" else f"{n:.1f} {unit}"
        n /= 1024
    return ""


def _drives() -> list[Path]:
    return [Path(f"{c}:\\") for c in string.ascii_uppercase if os.path.exists(f"{c}:\\")]


async def pick(page: ft.Page, title: str, *, directory: bool = False,
               start: Optional[str] = None, exts: Optional[list[str]] = None) -> Optional[str]:
    # None means cancelled, same as the native dialogs
    fut: asyncio.Future = asyncio.get_running_loop().create_future()
    here: dict = {"dir": Path(start) if start and Path(start).is_dir() else Path.home(),
                  "all": not exts, "hidden": False}
    want = {e.lower().lstrip(".") for e in exts or []}

    path_box = ft.TextField(dense=True, prefix_icon=ft.Icons.FOLDER_OPEN,
                            hint_text="Type a path and press Enter")
    listing = ft.ListView(height=340, spacing=0)
    note = ft.Text("", size=12, color=MUTED)

    def done(value: Optional[str]):
        if not fut.done():
            fut.set_result(value)
            page.pop_dialog()

    def entries(d: Path):
        dirs, files = [], []
        for p in d.iterdir():
            if not here["hidden"] and p.name.startswith("."):
                continue
            try:
                is_dir = p.is_dir()
            except OSError:
                continue
            if is_dir:
                dirs.append(p)
            elif not directory and (here["all"] or p.suffix.lower().lstrip(".") in want):
                files.append(p)
        key = lambda p: p.name.lower()
        return sorted(dirs, key=key), sorted(files, key=key)

    def scan(d: Path):
        # off the UI thread: a network share or a sleeping disk can take seconds
        dirs, files = entries(d)
        shown = (dirs + files)[:LIMIT]
        sizes = {}
        for p in shown[len(dirs):]:
            try:
                sizes[p] = _size(p.stat().st_size)
            except OSError:
                pass
        return dirs, files, shown, sizes

    def tile(p: Path, folder: bool, sizes: Optional[dict] = None) -> ft.ListTile:
        sub = ft.Text(sizes[p], size=12, color=MUTED) if sizes and p in sizes else None
        label = str(p) if folder and p.parent == p else p.name
        return ft.ListTile(
            dense=True, leading=ft.Icon(ft.Icons.FOLDER if folder else ft.Icons.INSERT_DRIVE_FILE_OUTLINED,
                                        color=ACCENT if folder else MUTED, size=20),
            title=ft.Text(label, no_wrap=True, overflow=ft.TextOverflow.ELLIPSIS), subtitle=sub,
            on_click=(lambda _, p=p: go(p)) if folder else (lambda _, p=p: done(str(p))))

    def go(d: Optional[Path]):
        page.run_task(show, d)

    async def show(d: Optional[Path]):
        # None lists the drives (Windows only)
        here["asked"] = ask = here.get("asked", 0) + 1
        if d is None:
            here["dir"] = None
            path_box.value = ""
            listing.controls = [tile(p, True) for p in _drives()]
            note.value = "Drives"
            page.update()
            return
        note.value = "Loading ..."
        page.update()
        try:
            dirs, files, shown, sizes = await asyncio.to_thread(scan, d)
        except OSError as e:
            if ask == here["asked"]:
                note.value = f"Cannot open {d}: {e.strerror or e}"
                page.update()
            return
        if ask != here["asked"]:
            return   # a newer click already asked for another folder
        here["dir"] = d
        path_box.value = str(d)
        listing.controls = [tile(p, p in dirs, sizes) for p in shown]
        note.value = ("Only the first %d entries are shown." % LIMIT if len(dirs + files) > LIMIT
                      else "" if shown else "Empty folder")
        page.update()

    def up(_):
        d = here["dir"]
        if d is None:
            return
        go(None if sys.platform == "win32" and d.parent == d else d.parent)

    def typed(_):
        p = Path(path_box.value.strip()).expanduser()
        if p.is_dir():
            go(p)
        elif p.is_file() and not directory:
            done(str(p))
        else:
            note.value = "Not found"
            page.update()

    def toggle(key):
        def changed(e):
            here[key] = e.control.value
            if here["dir"] is not None:
                go(here["dir"])
        return changed

    path_box.on_submit = typed
    bar = [ft.IconButton(ft.Icons.ARROW_UPWARD, tooltip="Parent folder", on_click=up),
           ft.IconButton(ft.Icons.HOME_OUTLINED, tooltip="Home",
                         on_click=lambda _: go(Path.home()))]
    if sys.platform == "win32":
        bar.append(ft.IconButton(ft.Icons.STORAGE, tooltip="Drives", on_click=lambda _: go(None)))
    path_box.expand = True
    options = [ft.Switch(label="Hidden", value=False, on_change=toggle("hidden"),
                         active_color=ACCENT)]
    if exts and not directory:
        options.insert(0, ft.Switch(label="All files", value=False, on_change=toggle("all"),
                                    active_color=ACCENT))
    actions = [ft.TextButton("Cancel", on_click=lambda _: done(None))]
    if directory:
        actions.append(ft.FilledButton(
            "Select this folder",
            on_click=lambda _: done(str(here["dir"])) if here["dir"] else None))
    go(here["dir"])
    page.show_dialog(ft.AlertDialog(
        modal=True, title=ft.Text(title),
        content=ft.Container(ft.Column(
            [ft.Row([*bar, path_box], spacing=4, vertical_alignment=ft.CrossAxisAlignment.CENTER),
             ft.Row(options, spacing=16), listing, note], tight=True, spacing=8), width=520),
        actions=actions))
    return await fut
