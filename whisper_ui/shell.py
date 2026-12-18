# The frame around the pages: sidebar, dock, navigation, layout and the summary line.
from __future__ import annotations

from pathlib import Path
from typing import Optional

import flet as ft

from whisper_ui.config import save_settings
from whisper_ui.engines import device_vram
from whisper_ui.tables import SECTIONS, SUBTITLES
from whisper_ui.theme import ACCENT, BG, LINE, MUTED, NARROW, SELECTED, SIDE, TEXT


class Shell:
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
