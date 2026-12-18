# The Advanced page: options that follow the engine and the device.
from __future__ import annotations

import flet as ft

from whisper_ui.tables import ENGINES
from whisper_ui.theme import MUTED


class AdvancedView:
    # "NVIDIA GeForce RTX 4070 (cuda:0)" becomes "NVIDIA GeForce RTX 4070"
    def _device_name(self) -> str:
        label = dict(self.devices).get(self.cfg.device, self.cfg.device)
        return label.rsplit(" (", 1)[0]

    # shows only what the chosen engine and device make use of
    def _view_adv(self):
        c = self.cfg
        eng, gpu = c.engine, not c.device.startswith("cpu")
        decoding = {"whisper": ["temperature", "beam_size", "best_of", "patience"],
                    "faster": ["temperature", "beam_size", "best_of", "patience"],
                    "server": ["temperature"], "cpp": []}[eng]
        labels = {"temperature": "Temperature", "beam_size": "Beam size",
                  "best_of": "Best of", "patience": "Patience"}

        def cell(key, label, hint="", **col):
            return ft.Container(self._text_field(key, label, hint), col=col or {"xs": 12})
        views = []
        if decoding:
            views.append(self._card(
                self._grid([cell(k, labels[k], sm=3, xs=6) for k in decoding]),
                title="Decoding"))
        switches = []
        if eng != "server":
            switches.append(self._switch("word_ts", "Word-level timestamps", "slower"))
        if eng in ("whisper", "faster"):
            switches.append(self._switch("cond_prev", "Condition on previous text",
                                         "keeps context"))
        if eng == "whisper":
            if gpu:
                switches.append(self._switch("fp16", "Half precision", "faster on a GPU"))
            switches.append(self._switch("verbose", "Verbose output", "print segments live"))
        if switches:
            views.append(self._card(*switches, title="Behaviour"))
        # the prompt reaches every engine; threads only matter on a CPU, and
        # extra arguments only exist for the whisper command
        more = [self._grid([cell("prompt", "Initial prompt",
                                 "Names and terms to bias the transcript", xs=12)])]
        row = []
        if eng == "cpp" or (eng == "whisper" and not gpu):
            row.append(cell("threads", "CPU threads", sm=4, xs=12))
        if eng == "whisper" and not c.locked:
            row.append(cell("extra", "Extra CLI arguments", sm=8 if row else 12, xs=12))
        if row:
            more.append(self._grid(row))
        views.append(self._card(*more, title="More"))
        views.append(ft.Text(
            f"Showing the options {ENGINES[eng]} uses on {self._device_name()}.",
            size=12, color=MUTED))
        return views
