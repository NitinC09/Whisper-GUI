#!/usr/bin/env python3

from __future__ import annotations

import os
import queue
import shlex
import shutil
import threading
import subprocess
import traceback
import importlib.util
import platform
import configparser
from pathlib import Path
from typing import Optional

import dearpygui.dearpygui as dpg
import whisper
from whisper.tokenizer import LANGUAGES

try:
    import torch
except Exception:
    torch = None

try:
    if os.environ.get("WHISPER_GUI_ENABLE_XPU") == "1":
        import intel_extension_for_pytorch
    else:
        raise ImportError("XPU support disabled by default; "
                           "set WHISPER_GUI_ENABLE_XPU=1 to enable")
except Exception:
    if torch is not None:
        torch.xpu = None

try:
    import pty
    import select
    HAVE_PTY = True
except Exception:
    HAVE_PTY = False

# =========================================================
#  palettes (RGBA tuples for DPG)
# =========================================================
PALETTES = {
    "light": dict(
        bg=(236, 236, 238), card=(252, 252, 253), card_inner=(245, 245, 247),
        border=(213, 213, 218), field=(255, 255, 255), field_border=(199, 199, 204),
        text=(28, 28, 30), muted=(120, 120, 128),
        accent=(0, 115, 255), accent_hover=(0, 165, 255), accent_active=(0, 105, 224),
        danger=(255, 59, 48), danger_hover=(255, 86, 76), danger_active=(224, 48, 38),
        exec=(220, 53, 47), exec_hover=(232, 72, 66), exec_active=(196, 42, 37),
        stop=(120, 120, 128), stop_hover=(138, 138, 146), stop_active=(104, 104, 112),
        ok=(40, 167, 69), warn=(200, 120, 0), bad=(215, 50, 40),
        log_bg=(255, 255, 255), scrollbar=(199, 199, 204), title=(28, 28, 30),
    ),
    "dark": dict(
        bg=(30, 30, 32), card=(44, 44, 46), card_inner=(38, 38, 40),
        border=(64, 64, 68), field=(54, 54, 58), field_border=(74, 74, 80),
        text=(245, 245, 247), muted=(152, 152, 158),
        accent=(10, 122, 255), accent_hover=(40, 165, 255), accent_active=(0, 110, 230),
        danger=(255, 69, 58), danger_hover=(255, 99, 90), danger_active=(220, 50, 42),
        exec=(235, 64, 58), exec_hover=(245, 90, 84), exec_active=(210, 50, 44),
        stop=(99, 99, 105), stop_hover=(120, 120, 126), stop_active=(86, 86, 92),
        ok=(48, 209, 88), warn=(255, 159, 10), bad=(255, 69, 58),
        log_bg=(38, 38, 40), scrollbar=(90, 90, 96), title=(245, 245, 247),
    ),
}

# Font sizes - headers are now larger
FONT_SIZE_BASE = 14
FONT_SIZE_TITLE = 20  # Increased for headers
FONT_SIZE_HEADER = 18  # For section headers
FONT_SIZE_MONO = 13


# ==========================================================
#  Dynamic Whisper / hardware discovery
# ==========================================================
_FALLBACK_LANGS = ["en", "es", "fr", "de", "it", "nl", "pt",
                   "ru", "zh", "ja", "ko", "ar", "hi"]
_FALLBACK_MODELS = ["tiny", "base", "small", "medium", "large", "turbo"]
_VRAM_BY_KEYWORD = {"tiny": 1, "base": 1, "small": 2,
                    "medium": 5, "large": 10, "turbo": 6}


def _nvidia_smi_gpus() -> list[tuple[int, str, float]]:
    """Query GPU index/name/total-VRAM(GB) via nvidia-smi in a throwaway
    subprocess. Deliberately avoids importing/touching torch.cuda in this
    (the GUI's own) process, since doing so creates a CUDA context that
    permanently reserves GPU memory for as long as the GUI runs -- memory
    that then isn't available to the whisper subprocess we later launch."""
    exe = shutil.which("nvidia-smi")
    if not exe:
        return []
    try:
        out = subprocess.run(
            [exe, "--query-gpu=index,name,memory.total",
             "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=5, check=True,
        ).stdout
    except Exception:
        return []
    gpus = []
    for line in out.strip().splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) != 3:
            continue
        try:
            idx = int(parts[0])
            total_gb = float(parts[2]) / 1024  # memory.total is in MiB
        except ValueError:
            continue
        gpus.append((idx, parts[1], total_gb))
    return gpus


def discover_languages() -> list[str]:
    try:
        return ["auto"] + sorted(LANGUAGES, key=lambda c: LANGUAGES[c].lower())
    except Exception:
        return ["auto"] + _FALLBACK_LANGS


def language_label(code: str) -> str:
    if code == "auto":
        return "Auto-detect"
    try:
        name = LANGUAGES.get(code)
        return f"{name.title()} ({code})" if name else code
    except Exception:
        return code


def discover_models() -> list[str]:
    try:
        return list(whisper.available_models())
    except Exception:
        return list(_FALLBACK_MODELS)


def model_vram_gb(model: str) -> int:
    for kw, gb in _VRAM_BY_KEYWORD.items():
        if kw in model:
            return gb
    return 1


def discover_devices() -> list[tuple[str, str]]:
    devices: list[tuple[str, str]] = []
    for idx, name, _ in _nvidia_smi_gpus():
        devices.append((f"cuda:{idx}", f"{name} (cuda:{idx})"))
    if torch is not None:
        try:
            if importlib.util.find_spec("intel_extension_for_pytorch"):
                if getattr(torch, "xpu", None) and torch.xpu.is_available():
                    for i in range(torch.xpu.device_count()):
                        devices.append((f"xpu:{i}",
                                        f"{torch.xpu.get_device_name(i)} (xpu:{i})"))
        except Exception:
            pass
        try:
            if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
                devices.append(("mps", "Apple Silicon (mps)"))
        except Exception:
            pass
    devices.append(("cpu", "CPU"))
    return devices


# =======================================================
#  Background process worker
# =======================================================
class ProcessWorker(threading.Thread):
    def __init__(self, cmd: list[str], out_queue: queue.Queue, cwd=None):
        super().__init__(daemon=True)
        self.cmd, self.q, self.cwd = cmd, out_queue, cwd
        self._proc: Optional[subprocess.Popen] = None
        self._stopped = False

    def stop(self):
        self._stopped = True
        if self._proc and self._proc.poll() is None:
            try:
                self._proc.terminate()
                try:
                    self._proc.wait(timeout=0.5)
                except subprocess.TimeoutExpired:
                    self._proc.kill()
            except Exception:
                pass

    def run(self):
        self._run_pty() if HAVE_PTY else self._run_pipe()

    def _emit(self, text):
        self.q.put(("text", text))

    def _spawn(self, **kw) -> bool:
        env = {**os.environ, "PYTHONUNBUFFERED": "1"}
        try:
            self._proc = subprocess.Popen(self.cmd, cwd=self.cwd, env=env, **kw)
            return True
        except Exception as e:
            self._emit(f"[ERROR launching process: {e}]\n")
            self.q.put(("done", 1))
            return False

    def _finish(self):
        code = 1
        if self._proc:
            try:
                code = self._proc.wait()
            except Exception:
                code = 1
        self.q.put(("done", code))

    def _run_pty(self):
        master, slave = pty.openpty()
        if not self._spawn(stdout=slave, stderr=slave, stdin=slave,
                           bufsize=0, start_new_session=True, close_fds=True):
            os.close(master)
            os.close(slave)
            return
        os.close(slave)
        try:
            while not self._stopped:
                if master in select.select([master], [], [], 0.1)[0]:
                    try:
                        data = os.read(master, 4096)
                    except OSError:
                        break
                    if not data:
                        break
                    self._emit(data.decode("utf-8", errors="replace"))
        finally:
            try:
                os.close(master)
            except Exception:
                pass
        self._finish()

    def _run_pipe(self):
        if not self._spawn(stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                           bufsize=1, text=True):
            return
        try:
            for line in self._proc.stdout:  # type: ignore[union-attr]
                if self._stopped:
                    break
                self._emit(line)
        except Exception as e:
            self._emit(f"[GUI error reading output: {e}]\n")
        self._finish()


# ============================================================
#  Main application
# ============================================================
class WhisperDPG:
    TASKS = ["transcribe", "translate"]
    OUTPUT_FORMATS = ["txt", "vtt", "srt", "tsv", "json", "all"]
    STRIP_EXTS = OUTPUT_FORMATS[:-1] + ["doc", "docx", "pdf", "csv",
                                        "mp3", "wav", "mp4"]
    WARNING_KEYWORDS = ("UserWarning", "FutureWarning", "DeprecationWarning",
                        "FP16 is not supported", "Performing inference on CPU")
    SETTINGS_PATH = Path.home() / ".config" / "whisper-gui" / "settings.ini"
    DEFAULT_OUTPUT_DIR = Path.home() / "Whisper-Transcripts"
    MAX_LOG_CHARS = 200_000

    # Window defaults. Card heights are computed dynamically on resize (see
    # _relayout); these are only the *minimum* heights a card may shrink to.
    VIEWPORT_W = 960
    VIEWPORT_H = 900
    COL_W = 280
    LABEL_GAP = 48
    MIN_CONFIG = 80
    MIN_OPTIONS = 250
    MIN_CONTROL = 116
    MIN_OUTPUT = 120

    def __init__(self):
        self.languages = discover_languages()
        self.lang_labels = [language_label(c) for c in self.languages]
        self._lang_by_label = dict(zip(self.lang_labels, self.languages))
        self.models = discover_models()
        self.devices = discover_devices()
        self.device_labels = [d[1] for d in self.devices]
        self._device_by_label = {lbl: did for did, lbl in self.devices}

        self.theme = "light"
        self.worker: Optional[ProcessWorker] = None
        self.out_q: queue.Queue = queue.Queue()
        self.custom_name: Optional[str] = None
        self.log_clean: list[str] = []
        self.log_warnings: list[str] = []
        self.live_buf: list[str] = []
        self._last_dirs: dict[str, str] = {}

        self._themes: dict[str, int] = {}
        self._fonts: dict[str, int] = {}
        self._muted_tags: list[str] = []
        self._title_tags: list[str] = []
        self._card_tags: list[str] = []

    # =====================================================================
    #  Build
    # =====================================================================
    def build(self):
        dpg.create_context()
        self._load_fonts()
        self._build_themes()
        self._build_main_window()
        dpg.create_viewport(title="Whisper GUI", width=self.VIEWPORT_W,
                            height=self.VIEWPORT_H, min_width=860, min_height=720)
        dpg.setup_dearpygui()
        dpg.set_primary_window("primary", True)
        if self._fonts.get("base"):
            dpg.bind_font(self._fonts["base"])
        self._apply_theme()
        dpg.set_viewport_resize_callback(self._relayout)
        dpg.set_frame_callback(1, self._on_frame)
        dpg.show_viewport()
        self._relayout()

    # ---- system fonts ------------------------------------------------------ #
    def _find_system_font(self, style: str) -> Optional[str]:
        """Return path to a system font file. style = 'regular', 'bold', or 'mono'."""
        system = platform.system()

        # ---- Windows ----
        if system == "Windows":
            fonts_dir = Path("C:/Windows/Fonts")
            if style == "regular":
                candidates = ["segoeui.ttf", "arial.ttf", "calibri.ttf"]
            elif style == "bold":
                candidates = ["segoeuib.ttf", "arialbd.ttf", "calibrib.ttf"]
            else:  # mono
                candidates = ["consola.ttf", "cour.ttf", "lucon.ttf"]
            for cand in candidates:
                p = fonts_dir / cand
                if p.exists():
                    return str(p)

        # ---- macOS ----
        elif system == "Darwin":
            if style == "regular":
                candidates = ["/System/Library/Fonts/SFNS.ttf",
                              "/System/Library/Fonts/Helvetica.ttc",
                              "/Library/Fonts/Arial.ttf"]
            elif style == "bold":
                candidates = ["/System/Library/Fonts/SFNS.ttf",  # same file, but DPG will render as is
                              "/System/Library/Fonts/Helvetica.ttc",
                              "/Library/Fonts/Arial Bold.ttf"]
            else:  # mono
                candidates = ["/System/Library/Fonts/SFNSMono.ttf",
                              "/System/Library/Fonts/Menlo.ttc"]
            for p in candidates:
                if Path(p).exists():
                    return p

        # ---- Linux (no external commands, just common paths) ----
        else:  # Linux & others
            system_font_path = "/usr/share/fonts"
            if style == "regular":
                candidates = [f"{system_font_path}/TTF/{f}" for f in ("DejaVuSans.ttf", "LiberationSans-Regular.ttf", "NotoSans-Regular.ttf")] + \
             [f"/usr/share/fonts/{d}/{f}" for d,f in [("dejavu","DejaVuSans.ttf"), ("liberation","LiberationSans-Regular.ttf"), ("noto","NotoSans-Regular.ttf")]]
            elif style == "bold":
                candidates = [f"{system_font_path}/TTF/{f}" for f in ("DejaVuSans-Bold.ttf", "LiberationSans-Bold.ttf", "NotoSans-Bold.ttf")] + \
             [f"/usr/share/fonts/{d}/{f}" for d,f in [("dejavu","DejaVuSans-Bold.ttf"), ("liberation","LiberationSans-Bold.ttf"), ("noto","NotoSans-Bold.ttf")]]
            else:  # mono
                candidates = [f"{system_font_path}/TTF/{f}" for f in ("DejaVuSansMono.ttf", "LiberationMono-Regular.ttf")] + \
             [f"/usr/share/fonts/{d}/{f}" for d,f in [("dejavu","DejaVuSansMono.ttf"), ("liberation","LiberationMono-Regular.ttf")]]
            for p in candidates:
                if Path(p).exists():
                    return p

        return None

    # ---- fonts using pyfonts ------------------------------------------- #
    def _load_fonts(self):
        """Load system sans-serif fonts for cross‑platform bold headers.
        Falls back to DPG's default font if nothing is found."""
        with dpg.font_registry():
            # Try to find a regular sans-serif font
            regular_path = self._find_system_font("regular")
            # Try to find a bold variant (separate file)
            bold_path = self._find_system_font("bold")

            if regular_path:
                try:
                    self._fonts["base"] = dpg.add_font(regular_path, FONT_SIZE_BASE)
                    # If a bold font exists, use it; otherwise reuse the regular font
                    bold_font_path = bold_path if bold_path else regular_path
                    self._fonts["bold"] = dpg.add_font(bold_font_path, FONT_SIZE_BASE)
                    self._fonts["header"] = dpg.add_font(bold_font_path, FONT_SIZE_HEADER)
                    self._fonts["title"] = dpg.add_font(bold_font_path, FONT_SIZE_TITLE)

                    # Monospace font
                    mono_path = self._find_system_font("mono")
                    if mono_path:
                        self._fonts["mono"] = dpg.add_font(mono_path, FONT_SIZE_MONO)
                    else:
                        self._fonts["mono"] = self._fonts["base"]
                    return
                except Exception as e:
                    print(f"Font loading error: {e}")

        # Fallback: Dear PyGui's default font
        print("No system font found – using Dear PyGui default font")
        self._fonts["base"] = None
        self._fonts["bold"] = None
        self._fonts["header"] = None
        self._fonts["title"] = None
        self._fonts["mono"] = None
    
    # ---- themes -------------------------------------------------------- #
    def _build_themes(self):
        for name, p in PALETTES.items():
            with dpg.theme() as theme:
                with dpg.theme_component(dpg.mvAll):
                    C, S = dpg.add_theme_color, dpg.add_theme_style
                    C(dpg.mvThemeCol_WindowBg, p["bg"])
                    C(dpg.mvThemeCol_ChildBg, p["card"])
                    C(dpg.mvThemeCol_PopupBg, p["card"])
                    C(dpg.mvThemeCol_Border, p["border"])
                    C(dpg.mvThemeCol_Text, p["text"])
                    C(dpg.mvThemeCol_TextDisabled, p["muted"])
                    C(dpg.mvThemeCol_FrameBg, p["field"])
                    C(dpg.mvThemeCol_FrameBgHovered, p["field"])
                    C(dpg.mvThemeCol_FrameBgActive, p["field"])
                    C(dpg.mvThemeCol_Button, p["accent"])
                    C(dpg.mvThemeCol_ButtonHovered, p["accent_hover"])
                    C(dpg.mvThemeCol_ButtonActive, p["accent_active"])
                    C(dpg.mvThemeCol_Header, p["accent"])
                    C(dpg.mvThemeCol_HeaderHovered, p["accent_hover"])
                    C(dpg.mvThemeCol_HeaderActive, p["accent_active"])
                    C(dpg.mvThemeCol_CheckMark, p["accent"])
                    C(dpg.mvThemeCol_Separator, p["border"])
                    C(dpg.mvThemeCol_ScrollbarBg, p["card"])
                    C(dpg.mvThemeCol_ScrollbarGrab, p["scrollbar"])
                    C(dpg.mvThemeCol_ScrollbarGrabHovered, p["muted"])
                    C(dpg.mvThemeCol_TitleBg, p["bg"])
                    C(dpg.mvThemeCol_TitleBgActive, p["bg"])
                    # Table colors -- used internally by the file/folder
                    # browse dialogs. Left unset, these fall back to
                    # ImGui's built-in dark defaults regardless of theme,
                    # which combined with our dark Text color made the
                    # file browser unreadable in light mode.
                    C(dpg.mvThemeCol_TableHeaderBg, p["card_inner"])
                    C(dpg.mvThemeCol_TableBorderStrong, p["border"])
                    C(dpg.mvThemeCol_TableBorderLight, p["border"])
                    C(dpg.mvThemeCol_TableRowBg, p["card"])
                    C(dpg.mvThemeCol_TableRowBgAlt, p["card_inner"])
                    C(dpg.mvThemeCol_MenuBarBg, p["card"])
                    C(dpg.mvThemeCol_NavHighlight, p["accent"])
                    C(dpg.mvThemeCol_ResizeGrip, p["border"])
                    C(dpg.mvThemeCol_ResizeGripHovered, p["accent_hover"])
                    C(dpg.mvThemeCol_ResizeGripActive, p["accent_active"])
                    C(dpg.mvThemeCol_Tab, p["card_inner"])
                    C(dpg.mvThemeCol_TabHovered, p["accent_hover"])
                    C(dpg.mvThemeCol_TabActive, p["accent"])
                    C(dpg.mvThemeCol_DragDropTarget, p["accent"])
                    S(dpg.mvStyleVar_FrameRounding, 6)
                    S(dpg.mvStyleVar_ChildRounding, 10)
                    S(dpg.mvStyleVar_WindowRounding, 10)
                    S(dpg.mvStyleVar_PopupRounding, 10)
                    S(dpg.mvStyleVar_GrabRounding, 6)
                    S(dpg.mvStyleVar_ScrollbarRounding, 8)
                    S(dpg.mvStyleVar_FramePadding, 10, 5)
                    S(dpg.mvStyleVar_WindowPadding, 14, 11)
                    S(dpg.mvStyleVar_ItemSpacing, 9, 6)
                    S(dpg.mvStyleVar_ItemInnerSpacing, 7, 4)
                    S(dpg.mvStyleVar_ChildBorderSize, 1)
                    S(dpg.mvStyleVar_FrameBorderSize, 1)
            self._themes[name] = theme

        self._themes["btn_exec"] = dpg.add_theme()
        self._themes["btn_stop"] = dpg.add_theme()
        self._themes["btn_accent"] = dpg.add_theme()
        self._themes["card"] = dpg.add_theme()

    def _rebuild_dynamic_themes(self):
        p = PALETTES[self.theme]
        for key, base, hov, act in (
                ("btn_exec", "exec", "exec_hover", "exec_active"),
                ("btn_stop", "stop", "stop_hover", "stop_active"),
                ("btn_accent", "accent", "accent_hover", "accent_active")):
            dpg.delete_item(self._themes[key], children_only=True)
            with dpg.theme_component(dpg.mvButton, parent=self._themes[key]):
                dpg.add_theme_color(dpg.mvThemeCol_Button, p[base])
                dpg.add_theme_color(dpg.mvThemeCol_ButtonHovered, p[hov])
                dpg.add_theme_color(dpg.mvThemeCol_ButtonActive, p[act])
                dpg.add_theme_color(dpg.mvThemeCol_Text, (255, 255, 255))
                dpg.add_theme_style(dpg.mvStyleVar_FrameRounding, 7)
        dpg.delete_item(self._themes["card"], children_only=True)
        with dpg.theme_component(dpg.mvChildWindow, parent=self._themes["card"]):
            dpg.add_theme_color(dpg.mvThemeCol_ChildBg, p["card"])
            dpg.add_theme_color(dpg.mvThemeCol_Border, p["border"])
            dpg.add_theme_style(dpg.mvStyleVar_WindowPadding, 14, 11)
            dpg.add_theme_style(dpg.mvStyleVar_ChildRounding, 10)

    def _apply_theme(self):
        self._rebuild_dynamic_themes()
        dpg.bind_theme(self._themes[self.theme])
        if dpg.does_item_exist("run_btn"):
            dpg.bind_item_theme("run_btn", self._themes["btn_exec"])
            dpg.bind_item_theme("stop_btn", self._themes["btn_stop"])
        for tag in self._card_tags:
            if dpg.does_item_exist(tag):
                dpg.bind_item_theme(tag, self._themes["card"])
        p = PALETTES[self.theme]
        for tag in self._muted_tags:
            if dpg.does_item_exist(tag):
                dpg.configure_item(tag, color=p["muted"])
        for tag in self._title_tags:
            if dpg.does_item_exist(tag):
                dpg.configure_item(tag, color=p["title"])
        self._refresh_vram()

    def toggle_theme(self):
        self.theme = "dark" if self.theme == "light" else "light"
        self._apply_theme()

    # ---- small UI helpers ---------------------------------------------- #
    def _header(self, text: str):
        """A bold section heading with larger font."""
        tag = dpg.generate_uuid()
        dpg.add_text(text, tag=tag, color=PALETTES[self.theme]["title"])
        # Use header font (bold, larger size)
        if self._fonts.get("header"):
            dpg.bind_item_font(tag, self._fonts["header"])
        elif self._fonts.get("bold"):
            dpg.bind_item_font(tag, self._fonts["bold"])
        self._title_tags.append(tag)

    def _caption(self, text: str):
        """A small secondary (muted) caption above a control."""
        tag = dpg.generate_uuid()
        dpg.add_text(text, tag=tag, color=PALETTES[self.theme]["muted"])
        self._muted_tags.append(tag)

    def _card(self, name: str, height: int):
        """A panel whose height is managed dynamically. Scrollbar appears only
        when the content genuinely overflows (no_scrollbar=False)."""
        self._card_tags.append(name)
        return dpg.child_window(height=height, border=True, tag=name,
                                autosize_x=True, no_scrollbar=False)

    # ---- layout -------------------------------------------------------- #
    def _build_main_window(self):
        with dpg.window(tag="primary", no_scrollbar=True, no_scroll_with_mouse=True):
            # Title bar row: title on the left, theme toggle pinned to the right.
            with dpg.group(horizontal=True, tag="titlebar"):
                t = dpg.generate_uuid()
                dpg.add_text("Whisper GUI", tag=t, color=PALETTES[self.theme]["title"])
                # Use title font (largest, bold)
                if self._fonts.get("title"):
                    dpg.bind_item_font(t, self._fonts["title"])
                elif self._fonts.get("bold"):
                    dpg.bind_item_font(t, self._fonts["bold"])
                self._title_tags.append(t)
                dpg.add_spacer(tag="title_spacer", width=800)
                dpg.add_button(label="Toggle theme", callback=self.toggle_theme,
                               width=130)

            # ---- Configuration ---- #
            self._header("Configuration")
            with self._card("card_config", self.MIN_CONFIG):
                self._caption("Whisper executable")
                with dpg.group(horizontal=True):
                    dpg.add_input_text(tag="exe", hint="Path to whisper executable",
                                       width=-250)
                    dpg.add_button(label="Browse", width=105,
                                   callback=lambda: self._open_file("exe"))
                    dpg.add_button(label="Auto-detect", width=115,
                                   callback=self.autodetect)

            # ---- Transcription Options ---- #
            self._header("Transcription Options")
            with self._card("card_options", self.MIN_OPTIONS):
                with dpg.group(horizontal=True):
                    with dpg.group():
                        self._caption("Input file")
                        with dpg.group(horizontal=True):
                            dpg.add_input_text(tag="audio", width=-122)
                            dpg.add_button(label="Pick File", width=105,
                                           callback=lambda: self._open_file("audio", media=True))
                self._caption("Output directory")
                with dpg.group(horizontal=True):
                    dpg.add_input_text(tag="outdir", width=-122,
                                       hint="Blank = default (input folder, else ~/Whisper-Transcripts)")
                    dpg.add_button(label="Browse", width=105, callback=self._open_dir)
                self._caption("Output filename")
                dpg.add_input_text(tag="outname", width=-122,
                                   hint="Leave empty to use input filename (default)")
                dpg.add_spacer(height=2)
                with dpg.group(horizontal=True):
                    with dpg.group():
                        self._caption("Task")
                        dpg.add_combo(self.TASKS, tag="task",
                                      default_value="transcribe", width=self.COL_W)
                    dpg.add_spacer(width=self.LABEL_GAP)
                    with dpg.group():
                        self._caption("Language")
                        dpg.add_combo(self.lang_labels, tag="language",
                                      default_value=self.lang_labels[0], width=self.COL_W)
                with dpg.group(horizontal=True):
                    with dpg.group():
                        self._caption("Model")
                        dpg.add_combo(self.models, tag="model",
                                      default_value=self._default_model(),
                                      width=self.COL_W, callback=self._refresh_vram)
                    dpg.add_spacer(width=self.LABEL_GAP)
                    with dpg.group():
                        self._caption("Output format")
                        dpg.add_combo(self.OUTPUT_FORMATS, tag="format",
                                      default_value="txt", width=self.COL_W)
                with dpg.group(horizontal=True):
                    with dpg.group():
                        self._caption("Device")
                        dpg.add_combo(self.device_labels, tag="device",
                                      default_value=self.device_labels[0],
                                      width=self.COL_W, callback=self._refresh_vram)
                    dpg.add_spacer(width=self.LABEL_GAP)
                    with dpg.group():
                        self._caption("VRAM check")
                        dpg.add_text("", tag="vram_status")
                dpg.add_spacer(height=2)
                self._caption("Extra CLI arguments")
                dpg.add_input_text(tag="extra", width=-1,
                                   hint="e.g. --temperature 0.0 --word_timestamps True")

            # ---- Control ---- #
            self._header("Control")
            with self._card("card_control", self.MIN_CONTROL):
                with dpg.group(horizontal=True):
                    dpg.add_button(label="Show Full Command",
                                   callback=self.update_preview, width=180)
                    dpg.add_input_text(tag="preview", readonly=True, width=-1)
                dpg.add_spacer(height=2)
                with dpg.group(horizontal=True):
                    dpg.add_button(label="EXECUTE", tag="run_btn",
                                   callback=self._safe(self.on_execute), width=-150, height=38)
                    dpg.add_button(label="STOP", tag="stop_btn",
                                   callback=self.on_stop, width=140, height=38,
                                   enabled=False)

            # ---- Live Output ---- #
            self._header("Live Output")
            with self._card("card_output", self.MIN_OUTPUT):
                live = dpg.add_input_text(tag="live", multiline=True, readonly=True,
                                          width=-1, height=-36)
                if self._fonts.get("mono"):
                    dpg.bind_item_font(live, self._fonts["mono"])
                with dpg.group(horizontal=True):
                    dpg.add_button(label="Copy to Clipboard", width=170,
                                   callback=self.copy_clipboard)
                    dpg.add_button(label="Clear Log", width=110, callback=self.clear_log)

        # bold font on the action buttons + mono on preview
        for tag in ("run_btn", "stop_btn"):
            if self._fonts.get("bold") and dpg.does_item_exist(tag):
                dpg.bind_item_font(tag, self._fonts["bold"])
        if self._fonts.get("mono") and dpg.does_item_exist("preview"):
            dpg.bind_item_font("preview", self._fonts["mono"])

        self._load_settings()
        self._refresh_vram()
    def _default_model(self) -> str:
        return "medium" if "medium" in self.models else self.models[0]

    # ---- dynamic resize ------------------------------------------------ #
    def _relayout(self, *_):
        """Distribute vertical space among the cards every time the viewport
        is resized, so the window fills the screen and only the cards that
        truly overflow get a scrollbar.

        Config and Control are content-height (fixed minimums). Transcription
        Options gets a comfortable fixed share. Live Output absorbs whatever
        space is left, down to a sensible floor."""
        if not dpg.does_item_exist("card_output"):
            return
        avail = dpg.get_viewport_client_height()
        avail_w = dpg.get_viewport_client_width()

        # keep the theme toggle pinned right as the window widens
        if dpg.does_item_exist("title_spacer"):
            dpg.configure_item("title_spacer", width=max(40, avail_w - 320))

        # chrome that isn't a card: window padding (top+bottom), the title row,
        # the four header labels, and inter-item spacing. Measured empirically
        # from the style (window pad 11*2, item spacing ~6 each).
        header_h = FONT_SIZE_HEADER + 8
        title_row = FONT_SIZE_TITLE + 14
        win_pad = 11 * 2
        spacing = 6 * 9  # spacers/gaps between the stacked elements
        overhead = win_pad + title_row + spacing + header_h * 4

        config_h = self.MIN_CONFIG
        control_h = self.MIN_CONTROL
        # Options must show all its rows without clipping; give it a comfortable
        # fixed height (its content is ~10 stacked rows).
        options_h = 310

        remaining = avail - overhead - config_h - control_h - options_h
        output_h = max(self.MIN_OUTPUT, remaining)

        dpg.configure_item("card_config", height=int(config_h))
        dpg.configure_item("card_options", height=int(options_h))
        dpg.configure_item("card_control", height=int(control_h))
        dpg.configure_item("card_output", height=int(output_h))

    # =====================================================================
    #  Modal confirmation
    # =====================================================================
    def _modal(self, title: str, message: str, on_yes,
               yes_label="Continue", no_label="Cancel", info=False, danger=False):
        tag = dpg.generate_uuid()
        vw = dpg.get_viewport_client_width()
        with dpg.window(label=title, modal=True, no_resize=True, tag=tag,
                        width=470, pos=(max(20, vw // 2 - 235), 120)):
            head = dpg.generate_uuid()
            dpg.add_text(title, tag=head, color=PALETTES[self.theme]["title"])
            if self._fonts.get("title"):
                dpg.bind_item_font(head, self._fonts["title"])
            dpg.add_separator()
            dpg.add_spacer(height=3)
            for line in message.split("\n"):
                dpg.add_text(line, wrap=430)
            dpg.add_spacer(height=9)
            with dpg.group(horizontal=True):
                def yes_cb():
                    dpg.delete_item(tag)
                    if on_yes:
                        self._safe(on_yes)()
                if info:
                    b = dpg.add_button(label="OK", width=120, callback=yes_cb)
                    dpg.bind_item_theme(b, self._themes["btn_accent"])
                    if self._fonts.get("bold"):
                        dpg.bind_item_font(b, self._fonts["bold"])
                else:
                    b = dpg.add_button(label=yes_label, width=150, callback=yes_cb)
                    dpg.bind_item_theme(
                        b, self._themes["btn_exec" if danger else "btn_accent"])
                    if self._fonts.get("bold"):
                        dpg.bind_item_font(b, self._fonts["bold"])
                    dpg.add_button(label=no_label, width=120,
                                   callback=lambda: dpg.delete_item(tag))

    def _toast(self, title: str, message: str):
        self._modal(title, message, on_yes=None, info=True)

    def _safe(self, fn):
        """Run fn and surface any exception as a toast instead of letting
        DearPyGui swallow it silently (which looks like 'nothing happens')."""
        def wrapped(sender=None, app_data=None, user_data=None):
            try:
                fn()
            except Exception:
                tb = traceback.format_exc()
                print(tb, flush=True)  # still goes to console if one is attached
                self._toast("Unexpected error", tb[-1500:])
        return wrapped

    # =====================================================================
    #  File dialogs
    # =====================================================================
    def _start_dir_for(self, target_tag: str) -> str:
        """Directory a file/folder picker for this field should open in:
        the field's current value if it points somewhere real, else the
        last directory we picked from for this field, else the cwd."""
        current = self._val(target_tag)
        if current:
            p = Path(current).expanduser()
            if p.is_dir():
                return str(p)
            if p.exists():
                return str(p.parent)
            if p.parent.exists():
                return str(p.parent)
        last = self._last_dirs.get(target_tag)
        if last and Path(last).exists():
            return last
        return str(Path.cwd())

    def _remember_dir(self, target_tag: str, picked_path: str):
        p = Path(picked_path).expanduser()
        d = p if p.is_dir() else p.parent
        if d.exists():
            self._last_dirs[target_tag] = str(d)

    def _open_file(self, target_tag: str, media=False):
        tag = dpg.generate_uuid()

        def cb(_, app_data):
            sel = app_data.get("file_path_name") or ""
            if sel:
                # DearPyGui's file dialog can literally append the active
                # ".*" catch-all filter to the picked path when the file
                # itself has no extension (e.g. a Unix executable like
                # "whisper"). Strip that back off if it happened.
                if sel.endswith(".*") and not Path(sel).exists():
                    stripped = sel[:-2]
                    if Path(stripped).exists():
                        sel = stripped
                dpg.set_value(target_tag, sel)
                self._remember_dir(target_tag, sel)

        with dpg.file_dialog(directory_selector=False, show=True, modal=True,
                             callback=cb, tag=tag, width=640, height=440,
                             default_path=self._start_dir_for(target_tag)):
            if media:
                dpg.add_file_extension(
                    "Media{.wav,.mp3,.m4a,.flac,.ogg,.mkv,.mp4,.webm}")
            dpg.add_file_extension(".*")

    def _open_dir(self):
        tag = dpg.generate_uuid()

        def cb(_, app_data):
            sel = app_data.get("file_path_name") or app_data.get("current_path") or ""
            if sel:
                dpg.set_value("outdir", sel)
                self._remember_dir("outdir", sel)

        dpg.add_file_dialog(directory_selector=True, show=True, modal=True,
                            callback=cb, tag=tag, width=640, height=440,
                            default_path=self._start_dir_for("outdir"))

    def autodetect(self):
        candidates = []
        cwd = Path.cwd()
        for v in (cwd / ".venv", cwd / "venv"):
            for b in ("bin", "Scripts"):
                for name in ("whisper", "whisper.exe"):
                    if (p := v / b / name).exists():
                        candidates.append(p)
        if sys_path := shutil.which("whisper"):
            candidates.append(Path(sys_path))

        if candidates:
            dpg.set_value("exe", str(candidates[0]))
            msg = f"Found whisper at:\n{candidates[0]}"
            if len(candidates) > 1:
                msg += "\n\n(Other installations found; prioritised local venv.)"
            self._toast("Auto-detect", msg)
        else:
            self._toast("Auto-detect",
                        "Could not find 'whisper' in a local venv or on PATH.")

    # =====================================================================
    #  Value accessors
    # =====================================================================
    def _val(self, tag: str) -> str:
        return (dpg.get_value(tag) or "").strip()

    def _lang_code(self) -> str:
        return self._lang_by_label.get(self._val("language"), "auto")

    def _device_id(self) -> str:
        return self._device_by_label.get(self._val("device"), "cpu")

    def _formats(self) -> list[str]:
        fmt = self._val("format")
        return [f for f in self.OUTPUT_FORMATS if f != "all"] if fmt == "all" else [fmt]

    def _resolve_outdir(self) -> Path:
        if raw := self._val("outdir"):
            return Path(raw).expanduser()
        if audio := self._val("audio"):
            parent = Path(audio).expanduser().parent
            if parent.exists():
                return parent
        return self.DEFAULT_OUTPUT_DIR

    # =====================================================================
    #  Command building
    # =====================================================================
    def _clean_name(self, name: str) -> str:
        if not name:
            return ""
        for ext in self.STRIP_EXTS:
            if name.lower().endswith(f".{ext}"):
                return self._clean_name(name[: -len(ext) - 1])
        return name

    def build_command(self, dry_run=False):
        exe = self._val("exe") or "whisper"
        audio = self._val("audio")
        if not audio:
            return "[choose an input file]"
        if (p := Path(exe)).is_dir():
            for name in ("whisper", "whisper.exe"):
                if (p / name).exists():
                    exe = str(p / name)
                    break

        argv = [exe, audio, "--model", self._val("model"),
                "--task", self._val("task"),
                "--output_dir", str(self._resolve_outdir()),
                "--device", self._device_id()]
        if (lang := self._lang_code()) != "auto":
            argv += ["--language", lang]
        if (fmt := self._val("format")) != "all":
            argv += ["--output_format", fmt]
        if extra := self._val("extra"):
            try:
                argv += shlex.split(extra)
            except ValueError:
                argv += extra.split()

        return " ".join(shlex.quote(x) for x in argv) if dry_run else argv

    def update_preview(self):
        dpg.set_value("preview", self.build_command(dry_run=True))

    # =====================================================================
    #  VRAM
    # =====================================================================
    def _device_vram(self, device_id: str) -> Optional[float]:
        if not device_id.startswith("cuda"):
            return None
        try:
            idx = int(device_id.split(":")[1])
        except Exception:
            return None
        for gidx, _, total_gb in _nvidia_smi_gpus():
            if gidx == idx:
                return total_gb
        return None

    def _refresh_vram(self, *_):
        if not dpg.does_item_exist("vram_status"):
            return
        dev = self._device_id()
        req = model_vram_gb(self._val("model"))
        vram = self._device_vram(dev)
        p = PALETTES[self.theme]
        if not dev.startswith("cuda"):
            text, color = "No VRAM limit (CPU/MPS/XPU)", p["ok"]
        elif vram is None:
            text, color = "VRAM check unavailable", p["warn"]
        elif vram >= req:
            text, color = f"Sufficient · {vram:.1f} GB", p["ok"]
        elif req - vram <= 1:
            text, color = f"Borderline · {vram:.1f}/{req} GB", p["warn"]
        else:
            text, color = f"Insufficient · {vram:.1f}/{req} GB", p["bad"]
        dpg.configure_item("vram_status", default_value=text, color=color)

    # =====================================================================
    #  Execute flow
    # =====================================================================
    def on_execute(self):
        audio = self._val("audio")
        if not audio or not Path(audio).expanduser().exists():
            self._toast("Missing input",
                        "Please select an existing audio or video file.")
            return
        self._save_settings()
        self.custom_name = self._clean_name(self._val("outname")) or None
        self._step_check_outdir()

    def _step_check_outdir(self):
        outdir = self._resolve_outdir()
        if outdir.exists():
            self._step_check_overwrite(outdir)
            return
        self._modal(
            "Create output folder?",
            f"This folder does not exist yet:\n\n{outdir}\n\nCreate it and continue?",
            on_yes=lambda: self._create_then_overwrite(outdir), yes_label="Create")

    def _create_then_overwrite(self, outdir: Path):
        try:
            outdir.mkdir(parents=True, exist_ok=True)
        except Exception as e:
            self._toast("Cannot create folder", str(e))
            return
        self._step_check_overwrite(outdir)

    def _step_check_overwrite(self, outdir: Path):
        base = self.custom_name or Path(self._val("audio")).expanduser().stem
        existing = [outdir / f"{base}.{fmt}" for fmt in self._formats()
                    if (outdir / f"{base}.{fmt}").exists()]
        if existing:
            listing = "\n".join(f"   •  {t.name}" for t in existing)
            self._modal(
                "File already exists",
                f"These file(s) already exist in:\n{outdir}\n\n{listing}\n\n"
                "Running now will OVERWRITE them. Continue?",
                on_yes=lambda: self._step_vram(outdir, base),
                yes_label="Overwrite", danger=True)
        else:
            self._step_vram(outdir, base)

    def _step_vram(self, outdir: Path, base: str):
        dev = self._device_id()
        if not dev.startswith("cuda"):
            self._step_summary(outdir, base)
            return
        req = model_vram_gb(self._val("model"))
        vram = self._device_vram(dev)
        if vram is None:
            self._modal(
                "GPU VRAM unknown",
                "Could not detect VRAM for the selected CUDA device.\n\n"
                "Proceeding may crash if memory is insufficient. Continue?",
                on_yes=lambda: self._step_summary(outdir, base))
        elif vram < req:
            self._modal(
                "Insufficient GPU memory",
                f"Your GPU has only {vram:.1f} GB VRAM, but '{self._val('model')}' "
                f"needs ~{req} GB.\nLikely to crash with out-of-memory.\n\nExecute anyway?",
                on_yes=lambda: self._step_summary(outdir, base),
                yes_label="Execute anyway", danger=True)
        else:
            self._step_summary(outdir, base)

    def _step_summary(self, outdir: Path, base: str):
        argv = self.build_command(dry_run=False)
        if isinstance(argv, str):
            self._toast("Invalid command", argv)
            return
        if stdbuf := shutil.which("stdbuf"):
            argv = [stdbuf, "-oL", "-eL"] + argv
        self.update_preview()
        summary = (
            f"Input:      {Path(self._val('audio')).name}\n"
            f"Task:       {self._val('task')}\n"
            f"Model:      {self._val('model')}\n"
            f"Language:   {language_label(self._lang_code())}\n"
            f"Device:     {self._val('device')}\n"
            f"Format:     {self._val('format')}\n"
            f"Output to:  {outdir}\n"
            f"Filename:   {base}.<format>\n\nStart transcription now?")
        self._modal("Confirm execution", summary,
                    on_yes=lambda: self._launch(argv), yes_label="Start")

    def _launch(self, argv):
        self.log_clean, self.log_warnings, self.live_buf = [], [], []
        dpg.set_value("live", "")
        dpg.configure_item("run_btn", enabled=False)
        dpg.configure_item("stop_btn", enabled=True)
        self.worker = ProcessWorker(argv, self.out_q)
        self.worker.start()

    def on_stop(self):
        if self.worker:
            self.worker.stop()
            self._append_live("[Process termination requested]\n")
            dpg.configure_item("stop_btn", enabled=False)

    # =====================================================================
    #  Per-frame queue drain + live log
    # =====================================================================
    def _on_frame(self):
        try:
            while True:
                kind, payload = self.out_q.get_nowait()
                if kind == "text":
                    self._append_live(payload)
                else:
                    self._on_finished(payload)
        except queue.Empty:
            pass
        dpg.set_frame_callback(dpg.get_frame_count() + 1, self._on_frame)

    def _append_live(self, text: str):
        wrote = False
        for line in text.splitlines(keepends=True):
            if any(k in line for k in self.WARNING_KEYWORDS):
                self.log_warnings.append(line.strip())
            else:
                self.log_clean.append(line.strip())
                self.live_buf.append(line)
                wrote = True
        if wrote:
            buf = "".join(self.live_buf)
            if len(buf) > self.MAX_LOG_CHARS:
                buf = buf[-self.MAX_LOG_CHARS:]
                self.live_buf = [buf]
            dpg.set_value("live", buf)

    def _on_finished(self, code: int):
        self._append_live(f"\n[Process finished with exit code {code}]\n")
        dpg.configure_item("run_btn", enabled=True)
        dpg.configure_item("stop_btn", enabled=False)
        self.worker = None
        if code == 0:
            if self.custom_name:
                self._rename_outputs()
            if self.log_warnings:
                self._toast("Done (with warnings)",
                            f"Finished successfully.\n\n{len(self.log_warnings)} warning "
                            "line(s) hidden. Copy copies only the clean transcript.")
            else:
                self._toast("Done", "Transcription finished successfully.")
        else:
            tail = "".join(self.live_buf)[-800:]
            self._toast("Error", f"Process failed (exit code {code}).\n\nLast output:\n{tail}")

    def _rename_outputs(self):
        audio = Path(self._val("audio")).expanduser()
        outdir = self._resolve_outdir()
        if not self.custom_name or not audio.exists():
            return
        renamed = []
        for fmt in self._formats():
            src = outdir / f"{audio.stem}.{fmt}"
            dst = outdir / f"{self.custom_name}.{fmt}"
            if src.exists():
                try:
                    if dst.exists() and src != dst:
                        dst.unlink()
                    src.rename(dst)
                    renamed.append(dst.name)
                except Exception as e:
                    self._append_live(f"\n[WARNING: failed to rename {src.name}: {e}]\n")
        if renamed:
            self._append_live(f"\n[Renamed output files: {', '.join(renamed)}]\n")

    # =====================================================================
    #  Log helpers
    # =====================================================================
    def clear_log(self):
        self.live_buf = []
        dpg.set_value("live", "")

    def copy_clipboard(self):
        clean = [ln for ln in self.log_clean
                 if not ln.startswith(("[Process finished with exit code",
                                       "[Renamed output files"))]
        try:
            dpg.set_clipboard_text("\n".join(clean))
            self._toast("Copied", "Transcript copied to clipboard (warnings excluded).")
        except Exception:
            self._toast("Copy failed", "Clipboard is unavailable in this environment.")

    # =====================================================================
    #  Settings
    # =====================================================================
    def _load_settings(self):
        if not self.SETTINGS_PATH.exists():
            return
        cp = configparser.ConfigParser()
        try:
            cp.read(self.SETTINGS_PATH)
        except Exception:
            return
        s = cp["whisper"] if cp.has_section("whisper") else {}
        for tag in ("exe", "audio", "outdir", "outname", "extra"):
            if s.get(tag):
                dpg.set_value(tag, s[tag])
        if s.get("task") in self.TASKS:
            dpg.set_value("task", s["task"])
        if s.get("format") in self.OUTPUT_FORMATS:
            dpg.set_value("format", s["format"])
        if s.get("model") in self.models:
            dpg.set_value("model", s["model"])
        if s.get("language", "auto") in self.languages:
            dpg.set_value("language", language_label(s.get("language", "auto")))
        if s.get("device") in self.device_labels:
            dpg.set_value("device", s["device"])
        if s.get("theme") in PALETTES:
            self.theme = s["theme"]
        if cp.has_section("last_dirs"):
            for key, val in cp["last_dirs"].items():
                if val and Path(val).exists():
                    self._last_dirs[key] = val

    def _save_settings(self):
        cp = configparser.ConfigParser()
        cp["whisper"] = {
            "exe": self._val("exe"), "audio": self._val("audio"),
            "outdir": self._val("outdir"), "outname": self._val("outname"),
            "extra": self._val("extra"),
            "task": self._val("task"), "format": self._val("format"),
            "model": self._val("model"), "language": self._lang_code(),
            "device": self._val("device"), "theme": self.theme,
        }
        if self._last_dirs:
            cp["last_dirs"] = self._last_dirs
        try:
            self.SETTINGS_PATH.parent.mkdir(parents=True, exist_ok=True)
            with open(self.SETTINGS_PATH, "w") as fh:
                cp.write(fh)
        except Exception:
            pass


def main():
    app = WhisperDPG()
    app.build()
    try:
        while dpg.is_dearpygui_running():
            dpg.render_dearpygui_frame()
    finally:
        app._save_settings()
        if app.worker:
            app.worker.stop()
        dpg.destroy_context()


if __name__ == "__main__":
    main()
