# The Export page.
from __future__ import annotations

import flet as ft

from whisper_ui.tables import OUTPUT_FORMATS
from whisper_ui.theme import MUTED


class ExportView:
    def _view_export(self):
        fmts = ft.SegmentedButton(
            segments=[ft.Segment(value=f, label=f".{f}" if f != "all" else "All")
                      for f in OUTPUT_FORMATS],
            selected=[self.cfg.format],
            on_change=lambda e: self._set("format", e.control.selected[0]))
        return [self._card(self._path_row("outdir", "Output folder", directory=True),
                           ft.Text("Leave blank to save next to the input file.", size=12,
                                   color=MUTED),
                           self._text_field("outname", "File name (optional)",
                                            "Same as the input file"),
                           title="Destination"),
                self._card(fmts, self._switch(
                               "drop_wordless", "Remove ***",
                               "drop lines without words, such as *** or ♪♪, from the output"),
                           ft.Text(
                    "Files with the same name in the output folder are overwritten.",
                    size=13, color=ft.Colors.AMBER), title="Format")]
