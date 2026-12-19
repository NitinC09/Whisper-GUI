# The Model page: engines, models, translation, and the keys and servers they need.
from __future__ import annotations

import asyncio

import flet as ft

from whisper_ui import apikeys
from whisper_ui import llm_translate as lt
from whisper_ui.engines import (
    find_cpp, fw_available, fw_downloaded, fw_models, is_downloaded, language_label, model_hint,
    model_vram_gb, scan_local, whisper_cache_dir)
from whisper_ui.tables import (
    ENGINES, ENGINE_NOTES, FW_COMPUTE, FW_SIZES, MODEL_PT, SEND_PER, TASKS, TIPS)
from whisper_ui.theme import ACCENT, FIELD, MUTED, SIDE


class ModelView:
    def _view_model(self):
        c = self.cfg
        task = ft.SegmentedButton(
            segments=[ft.Segment(value=t, label=t.capitalize()) for t in TASKS],
            selected=[c.task], on_change=self._on_task)
        engine = ft.SegmentedButton(
            segments=[ft.Segment(value=k, label=v) for k, v in ENGINES.items()],
            selected=[c.engine], on_change=self._on_transcriber)
        llm = c.llm_active()
        translating = c.task == "translate"
        # the same control as the language field, so the two are always the same height
        device = self._combo("Device", self.devices, c.device,
                             lambda k: self._set("device", k, vram=True), tip=TIPS["device"])
        # with an LLM the language is the target and sits in the translation card;
        # otherwise it is the spoken one. whisper.cpp and the server pick their own hardware
        row, names = [], []
        if not llm:
            row.append(ft.Container(self._language_combo(), col={"sm": 6, "xs": 12}))
            names.append("Language")
        if c.engine in ("whisper", "faster"):
            row.append(ft.Container(device, col={"sm": 6, "xs": 12}))
            names.append("device")
        self.vram_text = ft.Text(size=13)
        self._refresh_vram()
        self.model_cards: dict[str, ft.Container] = {}
        views = [self._card(task, title="Task")]
        # translating comes first: the model that translates is what the user chose the task for
        if translating:
            views.append(self._translation_card())
        views.append(self._card(engine, ft.Text(ENGINE_NOTES[c.engine], size=13, color=MUTED),
                                title="Transcribe with"))
        if row:
            views.append(self._card(self._grid(row),
                                    title=" and ".join(names).capitalize()))
        views += {"whisper": self._whisper_cards, "faster": self._faster_cards,
                  "cpp": self._cpp_cards, "server": self._server_cards}[c.engine]()
        return views

    def _language_combo(self) -> ft.Column:
        c = self.cfg
        return self._combo("Translate to" if c.llm_active() else "Spoken language",
                           [(k, language_label(k)) for k in self.languages],
                           c.language, lambda k: self._set("language", k))

    def _model_title(self, base: str) -> str:
        return f"{base} (transcribes the audio)" if self.cfg.llm_active() else base

    def _whisper_cards(self) -> list[ft.Control]:
        c = self.cfg
        own = self.pt_source == "local"

        async def pick_dir(_):
            await self.pick_path("model_dir", directory=True)

        def source(e):
            self.pt_source = e.control.selected[0]
            if self.pt_source == "official":
                if c.model.endswith(".pt"):
                    c.model = "medium"
            elif not c.model.endswith(".pt") and (found := scan_local(c.model_dir, c.local_files)):
                c.model = str(found[0])
            self._show()

        grid = self._grid
        pick = ft.SegmentedButton(
            segments=[ft.Segment(value="official", label="Official"),
                      ft.Segment(value="local", label="Local files")],
            selected=[self.pt_source], on_change=source)
        # shown with the local files only; it still applies to the official models too
        folder = self._line(
            self._text_field("model_dir", "Model folder", str(whisper_cache_dir()),
                             on_submit=lambda _: self._show()),
            ft.OutlinedButton("Browse", on_click=pick_dir))
        if own:
            mine = [self._model_card(str(p), p.stem, f"Local · {p.stat().st_size / 1e9:.1f} GB",
                                     tip=str(p)) for p in scan_local(c.model_dir, c.local_files)]
            body = [folder,
                    grid(mine) if mine else ft.Text(
                        "No .pt files found. Add one, or put them in the model folder.",
                        size=13, color=MUTED),
                    ft.OutlinedButton("Add model file", icon=ft.Icons.ADD,
                                      on_click=self.add_local_model)]
        else:
            body = [grid([self._model_card(m, m, f"{model_hint(m)} · ~{model_vram_gb(m)} GB",
                                           downloaded=is_downloaded(m, c.model_dir))
                          for m in self.models])]
        self._style_model_cards()
        return [self._card(pick, *body, self.vram_text,
                           title=self._model_title("Whisper model"))]

    def _faster_cards(self) -> list[ft.Control]:
        c = self.cfg
        if not fw_available():
            return [self._card(ft.Text(
                "faster-whisper is not installed. Install it with:  uv sync --extra faster",
                size=13, color=ft.Colors.AMBER), title="faster-whisper")]
        names = [n for n in FW_SIZES if not fw_models() or n in fw_models()]
        cards = [self._model_card(n, n, f"{model_hint(n)} · ~{model_vram_gb(n)} GB",
                                  downloaded=fw_downloaded(n)) for n in names]
        self._style_model_cards()

        async def pick_dir(_):
            await self.pick_path("fw_model", directory=True)
        compute = ft.Dropdown(
            **FIELD,
            value=c.fw_compute, label="Compute type", menu_height=300,
            tooltip=TIPS["fw_compute"],
            options=[ft.DropdownOption(key=k, text=k) for k in FW_COMPUTE],
            on_select=lambda e: self._set("fw_compute", e.control.value))
        return [self._card(self._grid(cards),
                           self.vram_text, title=self._model_title("faster-whisper model")),
                self._card(
                    self._line(self._text_field("fw_model", "Model name or folder",
                                                "e.g. large-v3, or a CTranslate2 folder"),
                               ft.OutlinedButton("Browse", on_click=pick_dir)),
                    compute, title="Custom model")]

    def _cpp_cards(self) -> list[ft.Control]:
        async def detect(_):
            if p := find_cpp():
                self.cfg.cpp_exe = str(p)
                self.fields["cpp_exe"].value = str(p)
                self._toast(f"Found whisper.cpp at {p}")
            else:
                self._toast("Could not find whisper-cli on PATH. Browse to it instead.")
            self.page.update()
        return [self._card(
            *([] if self.cfg.locked else [
                self._path_row("cpp_exe", "whisper.cpp program (whisper-cli)"),
                ft.OutlinedButton("Auto-detect", on_click=detect)]),
            self._path_row("cpp_model", "Model file (ggml .bin or .gguf)", kind="ggml"),
            ft.Text("The audio is converted to 16 kHz WAV with ffmpeg first.", size=13,
                    color=MUTED), title=self._model_title("whisper.cpp"))]

    def _server_cards(self) -> list[ft.Control]:
        async def fetch(_):
            await self.fetch_server_models()

        return [self._card(
            self._text_field("srv_endpoint", "Server address", "http://localhost:8080/v1"),
            self._line(self._text_field("srv_model", "Model id", "as the server names it"),
                       ft.OutlinedButton("Fetch", on_click=fetch)),
            *self._key_controls("server", "optional, or set WHISPER_GUI_SERVER_KEY"),
            ft.Text("Works with whisper.cpp's server, faster-whisper-server, LocalAI and "
                    "others that offer /v1/audio/transcriptions.", size=13, color=MUTED),
            title=self._model_title("Server"))]

    # the key field, plus the opt-in switch when a system keyring exists
    def _key_controls(self, slot: str, hint: str) -> list[ft.Control]:
        def changed(e):
            setattr(self, "srv_key" if slot == "server" else "llm_key", e.control.value)

        def remember(e):
            self.cfg.remember_key = e.control.value
            self._touch()
            if not e.control.value:
                self.page.run_task(self._forget_keys)
        controls: list[ft.Control] = [ft.TextField(
            value=self.srv_key if slot == "server" else self.llm_key, label="API key",
            hint_text=hint, password=True, can_reveal_password=True, **FIELD,
            on_change=changed)]
        if apikeys.keyring_available() and not self.cfg.locked:
            controls.append(ft.Switch(
                label="Remember in the system keyring", value=self.cfg.remember_key,
                tooltip="Kept by the desktop's keyring, not in the settings file",
                on_change=remember, active_color=ACCENT))
        return controls

    def _endpoint(self, slot: str) -> str:
        c = self.cfg
        if slot == "server":
            return c.srv_endpoint
        return c.llm_mem[c.llm_engine]["endpoint"] or lt.LLM_DEFAULT_ENDPOINT[c.llm_engine]

    async def _key(self, slot: str) -> str:
        if apikeys.has_secret(self._endpoint(slot)):
            self._toast("A password or token in the server address is not saved. "
                        "Use the API key field instead.")
        typed = self.srv_key if slot == "server" else self.llm_key
        key = await asyncio.to_thread(apikeys.resolve, typed, slot, self._endpoint(slot),
                                      self.cfg.remember_key)
        if key and apikeys.sends_in_clear(self._endpoint(slot)):
            self._warn("The API key is sent over plain http to another machine, so "
                       "others on the network could read it. Use an https address if "
                       "the server offers one.")
        return key

    async def _forget_keys(self):
        for slot in ("server", "llm"):
            await asyncio.to_thread(apikeys.delete_stored, slot, self._endpoint(slot))
        self._toast("Removed the saved keys from the keyring")

    async def fetch_server_models(self):
        c = self.cfg
        key = await self._key("server")
        try:
            models = await asyncio.to_thread(
                lt.LLMClient("openai", c.srv_endpoint, "", key).list_models)
        except Exception as e:
            self._toast(f"Could not list models: {e}")
            return
        if not models:
            self._toast("The server returned no models.")
            return
        m = await self._search_dialog("Choose model", [(x, x) for x in models])
        if m:
            c.srv_model = m
            if "srv_model" in self.fields:
                self.fields["srv_model"].value = m
            self._refresh_summary()
            self.page.update()

    async def add_local_model(self, _):
        if self.page.web:
            self._toast("Type the folder as seen from the machine running the app.")
            return
        path = await self._dialog("Choose a Whisper model (.pt)", False,
                                  self._start_dir("model_dir"), MODEL_PT, ["pt"])
        if not path:
            return
        if path not in self.cfg.local_files:
            self.cfg.local_files.append(path)
        self.cfg.model = path
        self.pt_source = "local"
        self._show()

    def _on_transcriber(self, e):
        self.cfg.engine = e.control.selected[0]
        self._show()

    def _translation_card(self) -> ft.Container:
        c, eng = self.cfg, self.cfg.llm_engine
        engine = ft.Dropdown(
            **FIELD,
            value=eng, label="Translate with", menu_height=300,
            options=[ft.DropdownOption(key=k, text=v) for k, v in lt.LLM_ENGINES.items()],
            on_select=self._on_engine)
        if eng == "whisper":
            note = ("Whisper's own translation only goes to English. Pick LM Studio or "
                    "Claude to translate into any language.")
            return self._card(engine, ft.Text(note, size=13, color=MUTED), title="Translation")
        mem = c.llm_mem[eng]

        def number(key, label, lo, hi):
            def changed(e):
                try:
                    setattr(c, key, max(lo, min(hi, int(e.control.value))))
                    self._touch()
                except ValueError:
                    pass
            return ft.TextField(value=str(getattr(c, key)), label=label, **FIELD,
                                tooltip=TIPS.get(key),
                                keyboard_type=ft.KeyboardType.NUMBER, on_change=changed,
                                col={"xs": 6, "sm": 3})

        def remember(key):
            def changed(e):
                if c.locked:
                    return
                mem[key] = e.control.value
                self._touch()
            return changed

        per = ft.SegmentedButton(
            segments=[ft.Segment(value=k, label=v) for k, v in SEND_PER.items()],
            selected=[c.llm_send_per], on_change=self._on_send_per)
        by_time = c.llm_send_per == "time"
        sizing = (number("llm_seconds", "Seconds per request", 1, 3600) if by_time
                  else number("llm_batch", "Lines per request", 1, 200))
        endpoint = ft.TextField(value=mem["endpoint"], label="Endpoint URL", read_only=c.locked, **FIELD,
                                on_change=remember("endpoint"))
        model = ft.TextField(value=mem["model"], label="Model id", **FIELD,
                             on_change=remember("model"))
        self.fields["llm_model"] = model

        async def fetch(_):
            await self.fetch_models()

        key_hint = ("required, or set ANTHROPIC_API_KEY" if eng == "anthropic"
                    else "optional, or set WHISPER_GUI_LLM_KEY")
        controls = [
            engine,
            self._language_combo(),
            ft.Text("Whisper transcribes first, then the model translates the files.",
                    size=13, color=MUTED),
            self._line(per, ft.Container(sizing, width=180)),
            endpoint,
            self._line(model, ft.OutlinedButton("Fetch", on_click=fetch)),
            *self._key_controls("llm", key_hint)]
        # unloading only makes sense for a model running on this machine
        if eng == "openai":
            sw = self._switch("llm_unload", "Unload model afterwards",
                              "frees VRAM on LM Studio or Ollama")
            controls.append(sw)
        return self._card(*controls, title="Translation")

    async def fetch_models(self):
        c = self.cfg
        key = await self._key("llm")
        try:
            models = await asyncio.to_thread(c.client(key).list_models)
        except Exception as e:
            hint = ("Check the API key and endpoint." if c.llm_engine == "anthropic"
                    else "Is LM Studio's server running? (Developer tab > Start Server)")
            self._toast(f"Could not list models: {e}. {hint}")
            return
        if not models:
            self._toast("The server returned no models. Download or load one first.")
            return

        m = await self._search_dialog("Choose model", [(x, x) for x in models])
        if m:
            c.llm_mem[c.llm_engine]["model"] = m
            if "llm_model" in self.fields:
                self.fields["llm_model"].value = m
            self._touch()
            self.page.update()

    def _on_engine(self, e):
        self.cfg.llm_engine = e.control.value
        self._touch()
        self._show()

    def _on_send_per(self, e):
        self.cfg.llm_send_per = e.control.selected[0]
        self._touch()
        self._show()

    def _model_card(self, key: str, title: str, sub: str, downloaded=None, tip="") -> ft.Container:
        # fixed height and one-line texts keep the grid even
        head = [ft.Text(title, size=14, weight=ft.FontWeight.W_600, no_wrap=True,
                        overflow=ft.TextOverflow.ELLIPSIS, expand=True)]
        if downloaded is not None:
            head.append(ft.Icon(
                ft.Icons.CHECK if downloaded else ft.Icons.CLOUD_DOWNLOAD_OUTLINED,
                size=16, color=ACCENT if downloaded else MUTED,
                tooltip="Downloaded" if downloaded else "Downloads on first use"))
        card = ft.Container(
            ft.Column([ft.Row(head, spacing=6),
                       ft.Text(sub, size=12, color=MUTED, no_wrap=True,
                               overflow=ft.TextOverflow.ELLIPSIS)], spacing=2,
                      alignment=ft.MainAxisAlignment.CENTER),
            height=64, padding=ft.Padding(left=14, right=14, top=0, bottom=0),
            border_radius=10, ink=True, col={"xs": 6, "md": 4}, tooltip=tip or sub,
            on_click=lambda _: self._pick_model(key))
        self.model_cards[key] = card
        return card

    def _model_attr(self) -> str:
        return "fw_model" if self.cfg.engine == "faster" else "model"

    def _style_model_cards(self):
        cur = getattr(self.cfg, self._model_attr())
        for m, c in self.model_cards.items():
            on = m == cur
            c.bgcolor = "#1d2b27" if on else SIDE
            c.border = ft.Border.all(1, ACCENT if on else "#2f3540")

    def _pick_model(self, m: str):
        setattr(self.cfg, self._model_attr(), m)
        if "fw_model" in self.fields:
            self.fields["fw_model"].value = m
        self._style_model_cards()
        self._refresh_vram()
        self._refresh_summary()
        self.page.update()
