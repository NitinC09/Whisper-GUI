# Small building blocks the views share: fields, switches, cards, rows and the searchable list.
from __future__ import annotations

import asyncio
from typing import Optional

import flet as ft

from whisper_ui.tables import OWNER_ONLY, TIPS
from whisper_ui.theme import ACCENT, CARD, FIELD, GAP, LINE, MUTED, SIDE


class Widgets:
    # ----- small widgets -----
    def _text_field(self, key: str, label: str, hint: str = "", **kw) -> ft.TextField:
        locked = self.cfg.locked and key in OWNER_ONLY

        def changed(e):
            if locked:
                return
            setattr(self.cfg, key, e.control.value)
            self._refresh_summary()
        f = ft.TextField(value=getattr(self.cfg, key), label=label, hint_text=hint,
                         tooltip=TIPS.get(key), on_change=changed, read_only=locked,
                         **FIELD, **kw)
        self.fields[key] = f
        return f

    def _switch(self, key: str, label: str, hint: str) -> ft.Switch:
        def changed(e):
            setattr(self.cfg, key, e.control.value)
            self._refresh_summary()
        return ft.Switch(label=f"{label}  ({hint})", value=getattr(self.cfg, key),
                         tooltip=TIPS.get(key), on_change=changed, active_color=ACCENT)

    def _card(self, *controls, title: str = "") -> ft.Container:
        col = ft.Column(spacing=GAP, controls=list(controls))
        if title:
            col.controls.insert(0, ft.Text(title.upper(), size=12,
                                           color=MUTED))
        return ft.Container(col, padding=20, border_radius=14, bgcolor=CARD,
                            border=ft.Border.all(1, LINE))

    # layout helpers: every card builds its rows from these, so spacing and
    # alignment come out the same everywhere
    @staticmethod
    def _line(field_: ft.Control, button: Optional[ft.Control] = None) -> ft.Control:
        if button is None:
            return field_
        field_.expand = True
        return ft.Row([field_, button], spacing=GAP,
                      vertical_alignment=ft.CrossAxisAlignment.CENTER)

    @staticmethod
    @staticmethod
    def _grid(cells: list[ft.Control]) -> ft.ResponsiveRow:
        return ft.ResponsiveRow(cells, spacing=GAP, run_spacing=GAP,
                                vertical_alignment=ft.CrossAxisAlignment.START)

    def _path_row(self, key: str, label: str, *, directory=False, media=False,
                  kind="", primary=False) -> ft.Row:
        field_ = self._text_field(key, label)

        async def browse(_):
            await self.pick_path(key, directory=directory, media=media, kind=kind)
        # the main file of the app gets the filled button
        button = (ft.FilledButton("Browse", icon=ft.Icons.FOLDER_OPEN, on_click=browse)
                  if primary else ft.OutlinedButton("Browse", on_click=browse))
        return self._line(field_, button)

    # a list with a search box: entries that start with the typed text come first,
    # then the ones that merely contain it; Enter takes the first
    async def _search_dialog(self, title: str, items: list[tuple[str, str]]) -> Optional[str]:
        fut: asyncio.Future = self.loop.create_future()
        shown: list[tuple[str, str]] = []
        results = ft.ListView(height=340, spacing=0)

        def done(key):
            if not fut.done():
                fut.set_result(key)
                self.page.pop_dialog()

        def render(q: str = ""):
            q = q.strip().lower()
            starts = [i for i in items if i[1].lower().startswith(q)]
            rest = [i for i in items if q in i[1].lower() and i not in starts]
            shown[:] = starts + rest
            results.controls = [ft.ListTile(title=ft.Text(t), on_click=lambda _, k=k: done(k))
                                for k, t in shown]

        def typed(e):
            render(e.control.value)
            self.page.update()
        render()
        self.page.show_dialog(ft.AlertDialog(
            modal=True, title=ft.Text(title),
            content=ft.Container(ft.Column([
                ft.TextField(hint_text="Type to search", autofocus=True, **FIELD,
                             prefix_icon=ft.Icons.SEARCH, on_change=typed,
                             on_submit=lambda _: done(shown[0][0]) if shown else None),
                results], tight=True), width=420),
            actions=[ft.TextButton("Cancel", on_click=lambda _: done(None))]))
        return await fut

    # Flet's dropdown cannot filter by what a key starts with, so this is a text
    # field with a list under it: entries starting with the typed text only, or
    # the ones containing it when none start with it
    def _combo(self, label: str, items: list[tuple[str, str]], current: str, on_pick,
               tip: str = "") -> ft.Column:
        names = dict(items)
        state = {"key": current, "hits": items, "gen": 0}
        rows = ft.ListView(spacing=0)
        box = ft.Container(rows, visible=False, border_radius=8, bgcolor=SIDE,
                           border=ft.Border.all(1, LINE))

        def fill(q: str = ""):
            q = q.strip().lower()
            if q:
                hits = ([i for i in items if i[1].lower().startswith(q)]
                        or [i for i in items if q in i[1].lower()])
            else:
                hits = items
            state["hits"] = hits
            rows.controls = [ft.ListTile(title=ft.Text(t), dense=True,
                                         on_click=lambda _, k=k: pick(k))
                             for k, t in hits]
            rows.height = max(48, min(280, 48 * len(hits)))

        def pick(key: str):
            state["key"] = key
            close()
            on_pick(key)

        def close():
            box.visible = False
            tf.value = names.get(state["key"], "")
            self.page.update()

        def show():
            state["gen"] += 1
            fill()
            box.visible = True
            tf.value = ""
            self.page.update()

        def typed(e):
            fill(e.control.value)
            box.visible = True
            self.page.update()

        # clicking outside closes the list, but a beat late: the click on an
        # entry arrives after the field has already lost focus
        def blurred(_):
            gen = state["gen"]

            async def later():
                await asyncio.sleep(0.35)
                if box.visible and state["gen"] == gen:
                    close()
            self.page.run_task(later)

        tf = ft.TextField(
            value=names.get(current, ""), label=label, tooltip=tip or None, **FIELD,
            on_focus=lambda _: show(),
            on_blur=blurred,
            on_change=typed, suffix_icon=ft.Icons.ARROW_DROP_DOWN,
            on_submit=lambda _: pick(state["hits"][0][0]) if state["hits"] else None)
        return ft.Column([tf, box], spacing=4)
