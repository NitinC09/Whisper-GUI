#!/usr/bin/env python3

import sys
import os
import shlex
import subprocess
import pty
import select
import shutil
import threading
import torch
import tkinter as tk
from tkinter import filedialog, messagebox
from pathlib import Path
from typing import Optional, List

from PySide6.QtCore import (
    Qt,
    QThread,
    Signal,
    QSettings,
    QTimer,
    QPropertyAnimation,
    QPoint,
    QSize,
)
from PySide6.QtGui import QTextCursor, QIcon, QPixmap, QColor
from PySide6.QtWidgets import (
    QApplication,
    QWidget,
    QLabel,
    QComboBox,
    QLineEdit,
    QPushButton,
    QPlainTextEdit,
    QFileDialog,
    QVBoxLayout,
    QHBoxLayout,
    QGroupBox,
    QMessageBox,
    QCheckBox, 
    QGridLayout,
    QFrame,
    QGraphicsDropShadowEffect,
    QListView,
)

# -------------------- Embedded QSS strings (light & dark) --------------------
LIGHT_QSS = r"""
QWidget#MainWindow { background-color: #f7f8fa; border: 1px solid #d0d7df; border-radius: 12px; }
QFrame#TitleBar { background-color: #ffffff; border-top-left-radius: 12px; border-top-right-radius: 12px; border-bottom: 1px solid #e3e5e8; }
QLabel#TitleLabel { color: #1e293b; font-weight: 600; font-size: 15px; font-family: 'Segoe UI', sans-serif; }
QPushButton.TitleBtn { background: transparent; border: none; color: #475569; border-radius: 6px; font-size: 13px; padding: 4px; }
QPushButton.TitleBtn:hover { background-color: #e5e7eb; }
QPushButton#BtnClose:hover { background-color: #ef4444; }

QGroupBox { margin-top: 16px; padding: 18px; padding-top: 20px; border-radius: 10px; background-color: #ffffff; border: 1px solid #e2e4e7; }
QGroupBox::title { left: 14px; padding: 0 6px; color: #1e293b; font-family: 'Segoe UI', sans-serif; font-size: 14px; font-weight: 900; subcontrol-position: top left; subcontrol-origin: margin; margin-top: -2px; background-color: #ffffff; }

QLabel { color: #111827; }

QLineEdit, QComboBox { border: 1px solid #cbd5e1; background-color: #f9fafb; border-radius: 8px; padding: 7px 10px; color: #111827; font-size: 13px; }
QLineEdit:focus, QComboBox:focus { border: 1px solid #6366f1; background-color: #ffffff; }

QPushButton { background-color: white; border: 1px solid #d1d5db; border-radius: 8px; padding: 6px 14px; font-weight: 600; color: #374151; }
QPushButton:hover { background-color: #f3f4f6; }
QPushButton#BtnExecute { background-color: #4f46e5; color: white; border: none; padding: 8px 16px; font-size: 14px; border-radius: 8px; }
QPushButton#BtnStop { background-color: #ef4444; color: white; border-radius: 8px; padding: 8px 16px; font-size: 14px; }

QPlainTextEdit { background-color: #f9fafb; color: #111827; border-radius: 10px; padding: 12px; font-family: Consolas, monospace; font-size: 13px; border: 1px solid #cbd5e1; }
QCheckBox { color: #374151; spacing: 8px; }
QCheckBox::indicator { width: 16px; height: 16px; border: 1px solid #cbd5e1; border-radius: 4px; background: #f9fafb; }
QCheckBox::indicator:checked { background-color: #4f46e5; border: 1px solid #4f46e5; image: url("data:image/svg+xml;utf8,<svg xmlns='http://www.w3.org/2000/svg' width='12' height='12' viewBox='0 0 24 24' fill='none' stroke='white' stroke-width='4' stroke-linecap='round' stroke-linejoin='round'><polyline points='20 6 9 17 4 12'/></svg>"); }
QMessageBox { background-color: #f7f8fa; }
"""

DARK_QSS = r"""
QWidget#MainWindow { background-color: #0b1020; border: 1px solid #111827; border-radius: 12px; }
QFrame#TitleBar { background-color: qlineargradient(spread:pad, x1:0, y1:0, x2:1, y2:0, stop:0 #071026, stop:1 #0b1228); border-top-left-radius: 12px; border-top-right-radius: 12px; border-bottom: 1px solid #111827; }
QLabel#TitleLabel { color: #e6eef8; font-weight: 600; font-size: 15px; }

QPushButton.TitleBtn { background: transparent; border: none; color: #e6eef8; border-radius: 6px; font-size: 13px; padding: 4px; }
QPushButton.TitleBtn:hover { background-color: rgba(255,255,255,0.04); }
QPushButton#BtnClose:hover { background-color: #ff6b6b; color: white; }

QGroupBox { margin-top: 16px; padding: 20px 18px 18px 18px; border-radius: 10px; background-color: #081225; border: 1px solid #0f1724; }
QGroupBox::title { color: #e6eef8; left: 14px; padding: 0 6px; font-family: 'Segoe UI', sans-serif; font-size: 14px; font-weight: 900; subcontrol-position: top left; subcontrol-origin: margin; margin-top: -4px; background-color: #081225; }

QLabel { color: #e6eef8; }

QLineEdit, QComboBox { border: 1px solid #1f2a37; background-color: #162035; border-radius: 8px; padding: 7px 10px; color: #e6eef8; font-size: 13px; }
QLineEdit:focus, QComboBox:focus { border: 1px solid #6366f1; background-color: #162035; }
QLineEdit[placeholderText]:empty { color: #9ca3af; }

/* ---- Combobox Dropdown Fix (Simplified to match Light Mode logic) ---- */
QComboBox QAbstractItemView {
    background-color: #162035;
    color: #e6eef8;
    border: 1px solid #374151;
    outline: 0;
    /* We set the selection background here. This handles the hover state natively */
    selection-background-color: #6366f1; /* Bright Indigo */
    selection-color: white;
}
/* Remove complex item selectors that were causing the outline-only bug */
QComboBox QAbstractItemView::item {
    border: none;
    padding: 4px;
}

QPushButton { background-color: #071122; border: 1px solid #1f2a37; border-radius: 8px; padding: 6px 14px; font-weight: 600; color: #e6eef8; }
QPushButton:hover { background-color: rgba(255,255,255,0.02); }
QPushButton#BtnExecute { background-color: #7c5cff; color: white; border: none; }
QPushButton#BtnStop { background-color: #ff6b6b; color: white; }

QPlainTextEdit { background-color: #162035; color: #e6eef8; border-radius: 10px; padding: 12px; font-family: Consolas, monospace; font-size: 13px; border: 1px solid #1f2a37; }
QLabel#FooterLabel { color: #9ca3af; font-size: 11px; }

QCheckBox { color: #e6eef8; spacing: 8px; }
QCheckBox::indicator { width: 16px; height: 16px; border: 1px solid #1f2a37; border-radius: 4px; background: #162035; }
QCheckBox::indicator:checked { background-color: #7c5cff; border: 1px solid #7c5cff; image: url("data:image/svg+xml;utf8,<svg xmlns='http://www.w3.org/2000/svg' width='12' height='12' viewBox='0 0 24 24' fill='none' stroke='white' stroke-width='4' stroke-linecap='round' stroke-linejoin='round'><polyline points='20 6 9 17 4 12'/></svg>"); }

/* ---- Global File Dialog Styling (for Non-Native Mode) ---- */
QFileDialog, QFileDialog QWidget { background-color: #0b1020; color: #e6eef8; }
QFileDialog QLabel { color: #e6eef8; }
QFileDialog QLineEdit { background-color: #162035; border: 1px solid #1f2a37; }
QFileDialog QPushButton { background-color: #162035; border: 1px solid #1f2a37; }
QFileDialog QPushButton:hover { background-color: #374151; }

/* The File List View */
QFileDialog QTreeView, QFileDialog QListView {
    background-color: #162035;
    color: #e6eef8;
    border: 1px solid #1f2a37;
    outline: 0;
}
/* We do similar simplification here: rely on selection-background-color if possible, but ListView styling is explicit */
QFileDialog QTreeView::item:hover, QFileDialog QListView::item:hover {
    background-color: #374151;
    color: white;
    border: none;
}
QFileDialog QTreeView::item:selected, QFileDialog QListView::item:selected {
    background-color: #6366f1;
    color: white;
    border: none;
}

/* Header for Details View */
QHeaderView::section {
    background-color: #081225;
    color: #e6eef8;
    padding: 4px;
    border: 1px solid #1f2a37;
}

/* Message Box */
QMessageBox { background-color: #0b1020; }
QMessageBox QLabel { color: #e6eef8; }
"""


# -------------------- Inline Fluent-like SVG icons --------------------
ICON_FILL_COLOR = "currentcolor"
ICONS = {
    "close": f"""<svg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 24 24'><path fill='{ICON_FILL_COLOR}' d='M18.3 5.71a1 1 0 0 0-1.41 0L12 10.59 7.11 5.7A1 1 0 0 0 5.7 7.11L10.59 12l-4.9 4.89a1 1 0 1 0 1.41 1.41L12 13.41l4.89 4.9a1 1 0 0 0 1.41-1.41L13.41 12l4.9-4.89a1 1 0 0 0 0-1.4z'/></svg>""",
    "min": f"""<svg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 24 24'><rect x='5' y='11' width='14' height='2' rx='1' fill='{ICON_FILL_COLOR}' /></svg>""",
    "max": f"""<svg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 24 24'><rect x='4' y='4' width='16' height='16' rx='2' fill='{ICON_FILL_COLOR}' /></svg>""",
    "restore": f"""<svg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 24 24'><path fill='{ICON_FILL_COLOR}' d='M7 7h10v10H7z'/></svg>""",
    "theme": f"""<svg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 24 24'><path fill='{ICON_FILL_COLOR}' d='M12 3a1 1 0 0 0 0 2 7 7 0 1 1-7 7 1 1 0 0 0-2 0 9 9 0 1 0 9-9z'/></svg>""",
}


# Helper to convert inline SVG into QIcon
def svg_to_icon(svg: str, color_hex: str = "#ffffff") -> QIcon:
    try:
        svg_colored = svg.replace(ICON_FILL_COLOR, color_hex.lstrip("#"))
        pix = QPixmap()
        if pix.loadFromData(svg_colored.encode("utf-8"), "SVG"):
            return QIcon(pix)
        else:
            print("Error loading SVG: Failed to parse SVG data.")
            return QIcon()
    except Exception as e:
        print(f"Error loading SVG: {e}")
        return QIcon()


def ensure_qss_files():
    system_path = Path.home() / ".local" / "bin" / "whisper_styles.qss"
    system_path_dark = Path.home() / ".local" / "bin" / "whisper_styles_dark.qss"
    if system_path.exists() and system_path_dark.exists():
        return
    
    p_light = Path("whisper_styles.qss")
    p_dark = Path("whisper_styles_dark.qss")
    p_light.write_text(LIGHT_QSS)
    p_dark.write_text(DARK_QSS)

# -------------------- PTY Process Worker --------------------
class ProcessWorker(QThread):
    text_out = Signal(str)
    finished_with_code = Signal(int)

    def __init__(self, cmd, cwd=None):
        super().__init__()
        self.cmd = cmd
        self.cwd = cwd
        self._master_fd = None
        self._proc: Optional[subprocess.Popen] = None
        self._stopped = False

    def run(self):
        master_fd, slave_fd = pty.openpty()
        self._master_fd = master_fd
        env = os.environ.copy()
        env["PYTHONUNBUFFERED"] = "1"

        try:
            cmd = (
                self.cmd
                if isinstance(self.cmd, (list, tuple))
                else shlex.split(self.cmd)
            )
            self._proc = subprocess.Popen(
                cmd,
                stdout=slave_fd,
                stderr=slave_fd,
                stdin=slave_fd,
                cwd=self.cwd,
                bufsize=0,
                start_new_session=True,
                env=env,
                close_fds=True,
            )
            os.close(slave_fd)
        except Exception as e:
            try:
                os.close(slave_fd)
            except Exception:
                pass
            self.text_out.emit(f"[ERROR launching process: {e}]")
            self.finished_with_code.emit(1)
            if self._master_fd:
                try:
                    os.close(self._master_fd)
                except Exception:
                    pass
            return

        try:
            while True:
                if self._stopped:
                    break
                r, _, _ = select.select([self._master_fd], [], [], 0.1)
                if self._master_fd in r:
                    try:
                        data = os.read(self._master_fd, 4096)
                        if not data:
                            break
                        text = data.decode("utf-8", errors="replace")
                        self.text_out.emit(text)
                    except OSError:
                        break
        except Exception as e:
            self.text_out.emit(f"[GUI Error reading output: {e}]")
        finally:
            if self._master_fd:
                try:
                    os.close(self._master_fd)
                except Exception:
                    pass

        rc = 1
        if self._proc:
            try:
                rc = self._proc.wait()
            except Exception:
                rc = 1
        self.finished_with_code.emit(rc)

    def stop(self):
        self._stopped = True
        if self._proc:
            try:
                self._proc.terminate()
                try:
                    self._proc.wait(timeout=0.5)
                except subprocess.TimeoutExpired:
                    self._proc.kill()
            except Exception:
                pass


# -------------------- Custom Title Bar Class --------------------
class CustomTitleBar(QFrame):
    def __init__(self, parent=None, title="App"):
        super().__init__(parent)
        self.setObjectName("TitleBar")
        self.parent = parent
        self.drag_pos = QPoint()

        self.setFixedHeight(36)

        layout = QHBoxLayout(self)
        layout.setContentsMargins(12, 0, 8, 0)
        layout.setSpacing(6)

        # Title label
        self.label = QLabel(title)
        self.label.setObjectName("TitleLabel")
        layout.addWidget(self.label)
        layout.addStretch()

        # Buttons
        self.btn_theme = QPushButton()
        self.btn_theme.setObjectName("BtnTheme")
        self.btn_theme.setProperty("class", "TitleBtn")
        self.btn_min = QPushButton()
        self.btn_min.setObjectName("BtnMin")
        self.btn_min.setProperty("class", "TitleBtn")
        self.btn_max = QPushButton()
        self.btn_max.setObjectName("BtnMax")
        self.btn_max.setProperty("class", "TitleBtn")
        self.btn_close = QPushButton()
        self.btn_close.setObjectName("BtnClose")
        self.btn_close.setProperty("class", "TitleBtn")

        for btn in (self.btn_theme, self.btn_min, self.btn_max, self.btn_close):
            btn.setFixedSize(36, 36)
            layout.addWidget(btn)

        # Button signals
        self.btn_close.clicked.connect(parent.close)
        self.btn_min.clicked.connect(parent.showMinimized)
        self.btn_max.clicked.connect(self.toggle_max)
        self.btn_theme.clicked.connect(self.parent.toggle_theme)

    def toggle_max(self):
        if self.parent.isMaximized():
            self.parent.showNormal()
            self.btn_max.setIcon(self.parent._get_icon("max"))
            self.btn_max.setToolTip("Maximize")
        else:
            self.parent.showMaximized()
            self.btn_max.setIcon(self.parent._get_icon("restore"))
            self.btn_max.setToolTip("Restore")
        self.btn_max.setIconSize(QSize(18, 18))

    # Dragging the window
    def mousePressEvent(self, event):
        if event.button() == Qt.LeftButton:
            self.drag_pos = event.globalPosition().toPoint()
            event.accept()

    def mouseMoveEvent(self, event):
        if event.buttons() & Qt.LeftButton and self.parent.isNormal():
            diff = event.globalPosition().toPoint() - self.drag_pos
            self.parent.move(self.parent.pos() + diff)
            self.drag_pos = event.globalPosition().toPoint()
            event.accept()

    def mouseReleaseEvent(self, event):
        self.drag_pos = QPoint()
        event.accept()


# -------------------- Main GUI --------------------
class WhisperGUI(QWidget):
    LANGUAGES = [
        "auto",
        "en",
        "es",
        "fr",
        "de",
        "it",
        "nl",
        "pt",
        "ru",
        "zh",
        "ja",
        "ko",
        "ar",
        "hi",
    ]
    TASKS = ["transcribe", "translate"]
    MODELS = ["tiny", "base", "small", "medium", "large", "turbo"]
    OUTPUT_FORMATS = ["txt", "vtt", "srt", "tsv", "json", "all"]
    COMMON_EXTENSIONS = OUTPUT_FORMATS[:-1] + ['doc', 'docx', 'pdf', 'csv', 'mp3', 'wav', 'mp4']

    WARNING_KEYWORDS = [
        "UserWarning",
        "FutureWarning",
        "DeprecationWarning",
        "FP16 is not supported",
        "Performing inference on CPU",
        "tqdm" # often creates messy progress bars in text output
    ]

    def __init__(self):
        super().__init__()
        self.setWindowTitle("Whisper GUI")
        self.setWindowFlag(Qt.FramelessWindowHint)
        self.setAttribute(Qt.WA_TranslucentBackground)

        # ---------------- Hardware Detection Strategy ----------------
        self.available_devices = []
        
        # 1. NVIDIA / AMD (via ROCm) Detection
        try:
            if torch.cuda.is_available():
                count = torch.cuda.device_count()
                for i in range(count):
                    name = torch.cuda.get_device_name(i)
                    self.available_devices.append((f"cuda:{i}", f"{name} (cuda:{i})"))
        except Exception as e:
            print(f"Error checking CUDA: {e}")
            pass
        
        # 2. Intel ARC / iGPU (via IPEX)
        try:
            import importlib.util
            # Check if the package exists without actually importing it yet
            if importlib.util.find_spec("intel_extension_for_pytorch") is not None:
                try:
                    import intel_extension_for_pytorch
                
                    # Now check if the hardware is actually available
                    if hasattr(torch, 'xpu') and torch.xpu.is_available():
                        count = torch.xpu.device_count()
                        for i in range(count):
                            name = torch.xpu.get_device_name(i)
                            self.available_devices.append((f"xpu:{i}", f"{name} (xpu:{i})"))
                except Exception:
                    # Suppress IPEX errors (e.g., version mismatch) so the GUI doesn't crash for NVIDIA users
                    pass
        except Exception as e:
            print(f"Error checking XPU: {e}")
            # Silently pass general check errors
            pass

        # 3. Apple Silicon (MPS)
        try:
            if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
                self.available_devices.append(("mps", "Apple Silicon (mps)"))
        except Exception as e:
            print(f"Error checking MPS: {e}")
            pass

        self.available_devices.append(("cpu", "CPU"))
        # --------------------------------------------------------

        self.resize(900, 800)
        self.setMinimumSize(850, 700)

        ensure_qss_files()

        self.settings = QSettings("whisper-gui", "whisper-gui")
        if not self.settings.value("theme"):
            self.settings.setValue("theme", "light")
        self.current_theme = self.settings.value("theme", "light")

        self.worker: Optional[ProcessWorker] = None
        self.custom_output_name: Optional[str] = None # Stores cleaned custom name for post-processing

        # Logs for separate handling
        self.log_clean: List[str] = []
        self.log_warnings: List[str] = []
        
        # VRAM requirements (GB)
        self.MODEL_VRAM = {
            "tiny": 1,
            "base": 1,
            "small": 2,
            "medium": 5,
            "large": 10,
            "turbo": 6,
        }
        
        self._build_ui()
        self._load_settings()
        self.apply_styles(first=True)
        self._apply_shadow()
        self._fade_in()

    def bold_text(self, text):
        """Wraps text in HTML bold tags (<b>) for display in QMessageBox."""
        return "<b>" + text + "</b>"

    def toggle_theme(self):
        self.current_theme = "dark" if self.current_theme == "light" else "light"
        self.settings.setValue("theme", self.current_theme)
        self.apply_styles()

    def _get_icon_color(self):
        return "#475569" if self.current_theme == "light" else "#e6eef8"

    def _get_icon(self, name):
        svg = ICONS.get(name)
        if name == "theme":
            return None
        if svg:
            color = self._get_icon_color()
            return svg_to_icon(svg, color)
        return None

    def apply_styles(self, first=False):
        fname = (
            "whisper_styles.qss"
            if self.current_theme == "light"
            else "whisper_styles_dark.qss"
        )
        css = ""
        try:
            if first:
                ensure_qss_files()
            css = Path(fname).read_text()
        except Exception:
            css = LIGHT_QSS if self.current_theme == "light" else DARK_QSS
        self.setStyleSheet(css)

        if hasattr(self, "title_bar"):
            self.title_bar.btn_theme.setText(
                "🌙" if self.current_theme == "dark" else "☀️"
            )
            self.title_bar.btn_theme.setToolTip("Toggle Theme")

            for name, btn in [
                ("close", self.title_bar.btn_close),
                ("min", self.title_bar.btn_min),
                ("max", self.title_bar.btn_max),
            ]:
                icon = self._get_icon(name)
                if icon:
                    btn.setIcon(icon)
                    btn.setIconSize(QSize(18, 18))

            if self.isMaximized():
                self.title_bar.btn_max.setIcon(self._get_icon("restore"))
            else:
                self.title_bar.btn_max.setIcon(self._get_icon("max"))

    def _apply_shadow(self):
        effect = QGraphicsDropShadowEffect(self)
        effect.setBlurRadius(30)
        effect.setColor(QColor(0, 0, 0, 80))
        effect.setOffset(0, 8)
        self.window_frame.setGraphicsEffect(effect)

    def _fade_in(self):
        self.setWindowOpacity(0.0)
        anim = QPropertyAnimation(self, b"windowOpacity", self)
        anim.setDuration(350)
        anim.setStartValue(0.0)
        anim.setEndValue(1.0)
        anim.start()
        self._anim = anim

    def _build_ui(self):
        container = QVBoxLayout(self)
        container.setContentsMargins(0, 0, 0, 0)

        self.window_frame = QFrame(self)
        self.window_frame.setObjectName("MainWindow")
        container.addWidget(self.window_frame)

        main = QVBoxLayout(self.window_frame)
        main.setContentsMargins(0, 0, 0, 0)
        main.setSpacing(0)

        self.title_bar = CustomTitleBar(self, title="Whisper GUI")
        main.addWidget(self.title_bar)

        content_widget = QWidget()
        content = QVBoxLayout(content_widget)
        content.setContentsMargins(14, 14, 14, 14)
        content.setSpacing(10)

        exe_box = QGroupBox("Configuration")
        exe_box.setStyleSheet("QGroupBox::title { font-weight: bold; }")
        exe_layout = QHBoxLayout()
        exe_layout.setSpacing(6)
        exe_layout.addWidget(QLabel("Executable:"))
        self.exe_path_input = QLineEdit()
        self.exe_path_input.setPlaceholderText("Path to whisper executable")
        exe_layout.addWidget(self.exe_path_input)
        exe_browse = QPushButton("Browse")
        exe_browse.clicked.connect(self.browse_executable)
        exe_guess = QPushButton("Auto-detect (PATH)")
        exe_guess.clicked.connect(self.autodetect)
        exe_layout.addWidget(exe_browse)
        exe_layout.addWidget(exe_guess)
        exe_box.setLayout(exe_layout)
        content.addWidget(exe_box)

        opts_box = QGroupBox("Transcription Options")
        opts_box.setStyleSheet("QGroupBox::title { font-weight: bold; }")
        opts_grid = QGridLayout()
        opts_grid.setSpacing(6)
        
        opts_grid.setColumnStretch(1, 10)
        opts_grid.setColumnStretch(3, 10)

        l_audio = QLabel("Input File:")
        l_out = QLabel("Output Dir:")
        l_lang = QLabel("Language:")
        l_task = QLabel("Task:")
        l_model = QLabel("Model:")
        l_fmt = QLabel("Format:")
        l_extra = QLabel("Extra CLI Args:")
        l_device = QLabel("Device:")
        
        l_out_name = QLabel("Output Filename:")
        self.out_name_input = QLineEdit()
        self.out_name_input.setPlaceholderText("Leave empty to use input filename (default)")
        self.out_name_input.setToolTip("Optional. If provided, the output file(s) will be renamed to this name.")

        self.lang_combo = QComboBox()
        self.lang_combo.addItems(self.LANGUAGES)
        self.task_combo = QComboBox()
        self.task_combo.addItems(self.TASKS)
        self.model_combo = QComboBox()
        self.model_combo.addItems(self.MODELS)
        self.format_combo = QComboBox()
        self.format_combo.addItems(self.OUTPUT_FORMATS)

        self.vram_status = QLabel("")
        self.vram_status.setStyleSheet("font-weight: bold;")

        self.out_dir_input = QLineEdit()
        out_b = QPushButton("Browse")
        out_b.clicked.connect(self.browse_output_dir)
        out_h = QHBoxLayout()
        out_h.addWidget(self.out_dir_input)
        out_h.addWidget(out_b)

        self.audio_input = QLineEdit()
        audio_b = QPushButton("Pick File")
        audio_b.clicked.connect(self.browse_audio_file)
        audio_h = QHBoxLayout()
        audio_h.addWidget(self.audio_input)
        audio_h.addWidget(audio_b)

        self.extra_args = QLineEdit()
        self.extra_args.setPlaceholderText(
            "Free form arguments (e.g. --temperature 0.0)"
        )
        
        self.device_combo = QComboBox()
        for device_id, display_name in self.available_devices:
            self.device_combo.addItem(display_name, device_id)
        self.device_combo.setToolTip("Select GPU or CPU for inference")

        # =======================================================
        # LAYOUT: 
        # Row 0: Input File (Spans 3 columns)
        # Row 1: Output Dir (Spans 3 columns)
        # Row 2: Output Filename (Spans 3 columns)
        # Row 3: Task | Language
        # Row 4: Model | Format
        # Row 5: Device | VRAM Status
        # Row 6: Extra CLI Args (Spans 3 columns)
        # =======================================================
        
        # Row 0: Input File
        opts_grid.addWidget(l_audio, 0, 0)
        opts_grid.addLayout(audio_h, 0, 1, 1, 3) # Span 3 columns (1, 2, 3)

        # Row 1: Output Dir
        opts_grid.addWidget(l_out, 1, 0)
        opts_grid.addLayout(out_h, 1, 1, 1, 3) # Span 3 columns (1, 2, 3)
        
        # Row 2: Output Filename
        opts_grid.addWidget(l_out_name, 2, 0)
        opts_grid.addWidget(self.out_name_input, 2, 1, 1, 3) # Span 3 columns (1, 2, 3)

        # Row 3: Task | Language (Symmetrical)
        opts_grid.addWidget(l_task, 3, 0)
        opts_grid.addWidget(self.task_combo, 3, 1)
        opts_grid.addWidget(l_lang, 3, 2)
        opts_grid.addWidget(self.lang_combo, 3, 3)

        # Row 4: Model | Format (Symmetrical)
        opts_grid.addWidget(l_model, 4, 0)
        opts_grid.addWidget(self.model_combo, 4, 1)
        opts_grid.addWidget(l_fmt, 4, 2)
        opts_grid.addWidget(self.format_combo, 4, 3)
        
        # Row 5: Device | VRAM Status (Symmetrical Grouping)
        opts_grid.addWidget(l_device, 5, 0)
        opts_grid.addWidget(self.device_combo, 5, 1)
        
        # Use an inner QHBoxLayout for the VRAM status label to control its stretching
        vram_h = QHBoxLayout()
        vram_h.addWidget(self.vram_status)
        vram_h.addStretch() 
        # Place the VRAM status group in columns 2-3 (Label/Status | Stretch)
        opts_grid.addLayout(vram_h, 5, 2, 1, 2) 

        # Row 6: Extra CLI Args
        opts_grid.addWidget(l_extra, 6, 0)
        opts_grid.addWidget(self.extra_args, 6, 1, 1, 3) 

        opts_box.setLayout(opts_grid)
        content.addWidget(opts_box)

        cmd_box = QGroupBox("Control")
        cmd_box.setStyleSheet("QGroupBox::title { font-weight: bold; }")
        cmd_layout = QVBoxLayout()
        top_h = QHBoxLayout()
        self.show_cmd_btn = QPushButton("Show Full Command")
        self.show_cmd_btn.clicked.connect(self.update_command_preview)
        top_h.addWidget(self.show_cmd_btn)
        top_h.addStretch()
        cmd_layout.addLayout(top_h)

        self.cmd_preview = QPlainTextEdit()
        self.cmd_preview.setReadOnly(True)
        self.cmd_preview.setFixedHeight(96)
        cmd_layout.addWidget(self.cmd_preview)

        btn_h = QHBoxLayout()
        self.run_btn = QPushButton("EXECUTE")
        self.run_btn.setObjectName("BtnExecute")
        self.run_btn.clicked.connect(self.on_execute)
        self.stop_btn = QPushButton("STOP")
        self.stop_btn.setObjectName("BtnStop")
        self.stop_btn.clicked.connect(self.on_stop)
        self.stop_btn.setEnabled(False)
        btn_h.addWidget(self.run_btn)
        btn_h.addWidget(self.stop_btn)
        cmd_layout.addLayout(btn_h)
        cmd_box.setLayout(cmd_layout)
        content.addWidget(cmd_box)

        live_box = QGroupBox("Live Output")
        live_box.setStyleSheet("QGroupBox::title { font-weight: bold; }")
        live_layout = QVBoxLayout()
        self.live_display = QPlainTextEdit()
        self.live_display.setReadOnly(True)
        live_layout.addWidget(self.live_display)
        copy_h = QHBoxLayout()
        self.copy_btn = QPushButton("Copy to Clipboard")
        self.copy_btn.clicked.connect(self.copy_to_clipboard)
        clear_btn = QPushButton("Clear Log")
        clear_btn.clicked.connect(self.live_display.clear)
        copy_h.addWidget(self.copy_btn)
        copy_h.addWidget(clear_btn)
        live_layout.addLayout(copy_h)
        live_box.setLayout(live_layout)
        content.addWidget(live_box, 1)

        footer = QLabel(" Select whisper executable, configure options, and execute.", objectName="FooterLabel") 
        content.addWidget(footer)

        main.addWidget(content_widget)

    def _load_settings(self):
        self.exe_path_input.setText(self.settings.value("exe_path", ""))
        self.out_dir_input.setText(self.settings.value("out_dir", ""))
        self.audio_input.setText(self.settings.value("audio_file", ""))
        self.extra_args.setText(self.settings.value("extra_args", ""))
        
        # Load new setting
        self.out_name_input.setText(self.settings.value("output_filename", ""))
        
        model = self.settings.value("model", "medium")
        if model in self.MODELS:
            self.model_combo.setCurrentText(model)
        lang = self.settings.value("language", "auto")
        if lang in self.LANGUAGES:
            self.lang_combo.setCurrentText(lang)
        task = self.settings.value("task", "transcribe")
        if task in self.TASKS:
            self.task_combo.setCurrentText(task)
        fmt = self.settings.value("output_format", "txt")
        if fmt in self.OUTPUT_FORMATS:
            self.format_combo.setCurrentText(fmt)

        saved_device_name = self.settings.value("device_text", "")
        index = self.device_combo.findText(saved_device_name)
        if index != -1:
            self.device_combo.setCurrentIndex(index)
        else:
            self.device_combo.setCurrentIndex(0) 

    def _save_settings(self):
        self.settings.setValue("exe_path", self.exe_path_input.text())
        self.settings.setValue("out_dir", self.out_dir_input.text())
        self.settings.setValue("audio_file", self.audio_input.text())
        self.settings.setValue("extra_args", self.extra_args.text())
        self.settings.setValue("model", self.model_combo.currentText())
        self.settings.setValue("language", self.lang_combo.currentText())
        self.settings.setValue("task", self.task_combo.currentText())
        self.settings.setValue("output_format", self.format_combo.currentText())
        self.settings.setValue("device_text", self.device_combo.currentText())
        
        # Save new setting
        self.settings.setValue("output_filename", self.out_name_input.text())
        
    def _clean_filename(self, filename: str) -> str:
        """Strips common file extensions from a filename."""
        if not filename:
            return ""
        
        name = filename
        for ext in self.COMMON_EXTENSIONS:
            if name.lower().endswith(f".{ext}"):
                # Recursively check case where user inputs "file.txt.srt"
                return self._clean_filename(name[:-len(f".{ext}")]) 
        return name

    def _rename_output_files(self):
        """
        Renames the output files generated by whisper from the audio base name
        to the user's custom name.
        """
        # 1. Get necessary paths and names
        audio_path = Path(self.audio_input.text().strip())
        output_dir = Path(self.out_dir_input.text().strip() or audio_path.parent)
        custom_name = self.custom_output_name # Already cleaned
        
        if not custom_name or not audio_path.exists():
            return # Should not happen if called correctly

        # Whisper output base name is the input file name without extension
        original_base_name = audio_path.stem

        # Determine which formats were generated
        formats_to_check = [self.format_combo.currentText()]
        if self.format_combo.currentText() == "all":
            formats_to_check = [f for f in self.OUTPUT_FORMATS if f != "all"]
        
        # 2. Perform renaming
        renamed_files = []
        for fmt in formats_to_check:
            original_file = output_dir / f"{original_base_name}.{fmt}"
            target_file = output_dir / f"{custom_name}.{fmt}"
            
            if original_file.exists():
                try:
                    # Delete existing target file first to prevent [WinError 183] on Windows 
                    # and ensure a clean rename operation.
                    if target_file.exists():
                        target_file.unlink() 
                    
                    original_file.rename(target_file)
                    renamed_files.append(target_file.name)
                except Exception as e:
                    self.append_live(f"\n[WARNING: Failed to rename {original_file.name} to {target_file.name}: {e}]")

        if renamed_files:
            self.append_live(f"\n[Successfully renamed output files: {', '.join(renamed_files)}]")

    def get_device_vram(self, device_id):
        """Returns total VRAM (GB) for a CUDA device, otherwise None."""
        if not device_id.startswith("cuda"):
            return None
        try:
            idx = int(device_id.split(":")[1])
            props = torch.cuda.get_device_properties(idx)
            # Return VRAM in GB
            return props.total_memory / 1024**3
        except Exception:
            # Catch errors if torch is not installed or device is unavailable
            return None

    def update_vram_status(self):
        """Updates UI label and tooltip when model/device changes."""
        model = self.model_combo.currentText()
        device_id = self.device_combo.currentData()

        req = self.MODEL_VRAM.get(model, 1)
        vram = self.get_device_vram(device_id)

        # CPU / MPS / XPU: no VRAM limit
        if device_id == "cpu": # or device_id == "mps" or device_id.startswith("xpu"):
            self.vram_status.setText("✓ Using CPU — no VRAM limits")
            self.vram_status.setStyleSheet("color: green; font-weight: bold;")
            self.vram_status.setToolTip("CPU/MPS/XPU device selected. VRAM checking is not applicable.")
            return

        # CUDA device - check VRAM
        if vram is None:
            self.vram_status.setText("⚠ VRAM Check Failed")
            self.vram_status.setStyleSheet("color: orange; font-weight: bold;")
            self.vram_status.setToolTip("Cannot read GPU VRAM. Proceed with caution.\n\nRequired VRAM for selected model: ~{} GB".format(req))
            return

        # Check against the requirement (vram >= req is sufficient)
        if vram >= req:
            # VRAM is sufficient (e.g., 5.7 GB >= 5 GB)
            self.vram_status.setText("✓ Sufficient VRAM")
            self.vram_status.setStyleSheet("color: green; font-weight: bold;")
            tooltip = (
                f"VRAM Check for '{model}' model:\n\n"
                f"• Model Requirement: ~{req}GB\n"
                f"• Available VRAM: {vram:.1f}GB\n\n"
                f"Status: VRAM is sufficient for the selected model."
            )
        elif req - vram <= 1:
            # VRAM is sufficient (e.g., 5.7 GB >= 5 GB with margin of 1GB)
            self.vram_status.setText("  Sufficient VRAM (Unstable)")
            self.vram_status.setStyleSheet("color: orange; font-weight: bold;")
            tooltip = (
                f"VRAM Check for '{model}' model:\n\n"
                f"• Model Requirement: ~{req}GB\n"
                f"• Available VRAM: {vram:.1f}GB\n\n"
                f"Status: VRAM might be sufficient for the selected model."
            )
        else:
            # VRAM is insufficient (e.g., 5.7 GB < 10 GB for 'large')
            self.vram_status.setText(
                "⚠ Insufficient VRAM"
            )
            self.vram_status.setStyleSheet("color: red; font-weight: bold;")
            tooltip = (
                f"VRAM Check for '{model}' model:\n\n"
                f"• Model Requirement: ~{req}GB\n"
                f"• Available VRAM: {vram:.1f}GB\n\n"
                f"Status: Insufficient VRAM!**\n"
                f"The process is highly likely to crash with an Out-of-Memory error."
            )
            
        self.vram_status.setToolTip(tooltip)
            
    def check_gpu_memory_warning(self):
        """Shows a warning if VRAM is insufficient, allowing the user to override."""
        model = self.model_combo.currentText()
        device_id = self.device_combo.currentData()
        
        # Only check CUDA devices
        if not device_id.startswith("cuda"):
            return True

        req = self.MODEL_VRAM.get(model, 1)
        vram = self.get_device_vram(device_id)

        if vram is None:
            # Cannot read VRAM, let the user proceed but issue a minor warning
            QMessageBox.warning(
                self,
                "GPU VRAM Unknown",
                "Could not detect VRAM for the selected CUDA device. Proceeding may lead to a crash if memory is insufficient."
            )
            return True # Allow execution

        # Check VRAM against the requirement
        if vram < req:
            res = QMessageBox.warning(
                self,
                "Insufficient GPU Memory!",
                f"<p>"
                f"Your GPU has only {vram:.1f}GB VRAM, but the selected model '{model}' requires ~{req} GB.<br>"
                f"The process is highly likely to crash with an Out-of-Memory error.<br><br>"
                f"Do you want to {self.bold_text('Execute')} anyway or {self.bold_text('Cancel')}?"
                f"</p>",
                QMessageBox.Yes | QMessageBox.Cancel,
                QMessageBox.Cancel,
            )
            # If the user chooses Cancel, stop the execution
            return res == QMessageBox.Yes
        
        # VRAM is sufficient
        return True

    # -------------------- IO Helpers (Forced Non-Native) --------------------
    def browse_executable(self):
        path, _ = QFileDialog.getOpenFileName(
            self, 
            "Select whisper executable", 
            filter="Executables (*.exe);;All Files (*)",
            options=QFileDialog.DontUseNativeDialog  # FORCE DARK MODE
        )
        if path:
            self.exe_path_input.setText(path)

    def autodetect(self):
        candidates = []
        cwd = Path.cwd()
        search_dirs = [cwd / ".venv", cwd / "venv"]
        bin_folders = ["bin", "Scripts"]
        
        for v_dir in search_dirs:
            for b_dir in bin_folders:
                p = v_dir / b_dir / "whisper"
                if p.exists() and os.access(p, os.X_OK):
                    candidates.append(p)
                p_exe = v_dir / b_dir / "whisper.exe"
                if p_exe.exists():
                    candidates.append(p_exe)

        sys_path = shutil.which("whisper")
        if sys_path:
            candidates.append(Path(sys_path))

        if candidates:
            final = str(candidates[0])
            self.exe_path_input.setText(final)
            
            msg = f"Found whisper at:\n{final}"
            if len(candidates) > 1:
                msg += "\n\n(Also found global/other installations, but prioritized local venv)"
            
            QMessageBox.information(self, "Auto-detect", msg)
        else:
            QMessageBox.warning(self, "Auto-detect", "Could not find 'whisper' in local venv or global PATH.")

    def browse_output_dir(self):
        d = QFileDialog.getExistingDirectory(
            self, 
            "Select output directory",
            options=QFileDialog.DontUseNativeDialog  # FORCE DARK MODE
        )
        if d:
            self.out_dir_input.setText(d)

    def browse_audio_file(self):
        f, _ = QFileDialog.getOpenFileName(
            self,
            "Select audio",
            "Audio Files (*.wav *.mp3 *.m4a *.flac *.ogg *.mkv *.mp4);;All Files (*)",
            options=QFileDialog.DontUseNativeDialog  # FORCE DARK MODE
        )
        if f:
            self.audio_input.setText(f)

    def update_command_preview(self):
        cmd = self.build_command(dry_run=True)
        self.cmd_preview.setPlainText(cmd)

    def build_command(self, dry_run=False):
        exe = self.exe_path_input.text().strip()
        if not exe:
            exe = "whisper"
        audio = self.audio_input.text().strip()
        if not audio:
            return "[choose audio file]"

        exe_path = Path(exe)
        if exe_path.is_dir():
            for name in ["whisper", "whisper.exe"]:
                p = exe_path / name
                if p.exists():
                    exe = str(p)
                    break

        argv = [str(exe), str(audio)]
        model = self.model_combo.currentText().strip()
        if model:
            argv += ["--model", model]
        lang = self.lang_combo.currentText().strip()
        if lang and lang != "auto":
            argv += ["--language", lang]
        task = self.task_combo.currentText().strip()
        if task:
            argv += ["--task", task]
        ofmt = self.format_combo.currentText().strip()
        if ofmt and ofmt != "all":
            argv += ["--output_format", ofmt]
        outdir = self.out_dir_input.text().strip()
        if outdir:
            argv += ["--output_dir", outdir]

        device_cmd = self.device_combo.currentData()
        if device_cmd:
            argv += ["--device", str(device_cmd)]

        extra = self.extra_args.text().strip()
        if extra:
            try:
                argv += shlex.split(extra)
            except ValueError:
                argv += extra.split()

        if dry_run:
            return " ".join(shlex.quote(x) for x in argv)
        return argv

    def on_execute(self):
        audio = self.audio_input.text().strip()
        if not audio or not Path(audio).exists():
            QMessageBox.warning(
                self, "Missing audio", "Please select an existing audio file."
            )
            return
            
        self._save_settings()

        # --- Custom Filename Logic and Warning ---
        custom_name_raw = self.out_name_input.text().strip()
        self.custom_output_name = self._clean_filename(custom_name_raw) if custom_name_raw else None

        # Warning/Confirmation Popup (If using default naming)
        if not self.custom_output_name:
            audio_path = Path(audio)
            output_dir = Path(self.out_dir_input.text().strip() or audio_path.parent)
            original_base_name = audio_path.stem
            
            # Check for any existing files that will be overwritten
            formats_to_check = [self.format_combo.currentText()]
            if self.format_combo.currentText() == "all":
                formats_to_check = [f for f in self.OUTPUT_FORMATS if f != "all"]
            
            will_overwrite = any((output_dir / f"{original_base_name}.{fmt}").exists() for fmt in formats_to_check)
            
            if will_overwrite:
                res = QMessageBox.warning(
                    self,
                    "Output Filename Empty - Potential Overwrite!",
                    f"<p>"
                    f"The {self.bold_text('Output Filename')} field is empty.<br><br>"
                    f"The transcribed file will {self.bold_text('overwrite')} any existing files with the same name and extension in the output directory ('{output_dir.name}/').<br><br>"
                    f"Do you want to {self.bold_text('Continue')} and {self.bold_text('overwrite')}, or {self.bold_text('Cancel')}?"
                    f"</p>",
                    QMessageBox.Ok | QMessageBox.Cancel,
                    QMessageBox.Cancel,
                )
                if res != QMessageBox.Ok:
                    return

        # -----------------------------------------------------------

        argv = self.build_command(dry_run=False)
        if isinstance(argv, str):
            QMessageBox.warning(self, "Invalid command", argv)
            return

        stdbuf = shutil.which("stdbuf")
        wrapped = [stdbuf, "-oL", "-eL"] + argv if stdbuf else argv

        pretty = " ".join(shlex.quote(x) for x in wrapped)
        self.cmd_preview.setPlainText(pretty)

        # -------------------- VRAM CHECK WARNING ---------------------
        if not self.check_gpu_memory_warning():
            return
        
        res = QMessageBox.question(
            self,
            "Confirm execute",
            #f"Execute the following command?\n\n{pretty}",
            "Are you sure you want to continue?",
            QMessageBox.Yes | QMessageBox.No,
            QMessageBox.Yes,
        )
        if res != QMessageBox.Yes:
            return

        # Initialize logging lists for this run
        self.log_clean = []
        self.log_warnings = []

        self.live_display.clear()
        self.run_btn.setEnabled(False)
        self.stop_btn.setEnabled(True)

        self.worker = ProcessWorker(wrapped)
        self.worker.text_out.connect(self.append_live)
        self.worker.finished_with_code.connect(self.on_finished)
        self.worker.start()

    def on_stop(self):
        if self.worker:
            self.worker.stop()
            self.append_live("[Process termination requested]")
            self.stop_btn.setEnabled(False)
            QTimer.singleShot(1400, lambda: self.run_btn.setEnabled(True))

    def append_live(self, text: str):
        # Process text line by line (pty might send chunks)
        lines = text.splitlines(keepends=True)
        
        for line in lines:
            stripped = line.strip()
            # Check for warnings
            is_warning = False
            for keyword in self.WARNING_KEYWORDS:
                if keyword in stripped:
                    is_warning = True
                    break
            
            if is_warning:
                # Log to warnings, do NOT show in live display
                self.log_warnings.append(stripped)
                # Optionally print to console for debug if needed: print(f"DEBUG-HIDDEN: {stripped}")
            else:
                # Log to clean transcript and show in UI
                self.log_clean.append(stripped)
                
                tc = self.live_display.textCursor()
                tc.movePosition(QTextCursor.End)
                self.live_display.setTextCursor(tc)
                self.live_display.insertPlainText(line)
                self.live_display.verticalScrollBar().setValue(
                    self.live_display.verticalScrollBar().maximum()
                )

    def on_finished(self, exit_code: int):
        self.append_live(f"\n[Process finished with exit code {exit_code}]")
        self.run_btn.setEnabled(True)
        self.stop_btn.setEnabled(False)
        
        if exit_code == 0:
            # --- RENAME LOGIC ---
            if self.custom_output_name:
                self._rename_output_files()
            # --------------------

            if self.log_warnings:
                # Process completed but had hidden warnings
                QMessageBox.information(
                    self, "Done with Warnings", 
                    f"Process completed successfully, but {len(self.log_warnings)} warnings were hidden from view.\n\n"
                    "The 'Copy to Clipboard' button will copy only the clean transcript."
                )
            else:
                # Clean success
                QMessageBox.information(
                    self, "Done", "Transcription finished successfully."
                )
        else:
            # Process failed
            # Get tail of live output for context
            error_details = self.live_display.toPlainText()[-1000:]
            QMessageBox.critical(
                self,
                "Error",
                f"Process failed (code {exit_code}).\n\nLast output:\n{error_details}",
            )

    def copy_to_clipboard(self):
        # Filter out the final exit-code marker
        clean_filtered = [
            line for line in self.log_clean
            if not line.strip().startswith("[Process finished with exit code") and
            not line.strip().startswith("[Successfully renamed output files")
        ]

        clean_text = "\n".join(clean_filtered)

        QApplication.clipboard().setText(clean_text)
        QMessageBox.information(self, "Copied", "Transcript copied to clipboard (warnings excluded).")

    def closeEvent(self, event):
        # Save (with and without execution)
        self._save_settings()

        if self.worker and self.worker.isRunning():
            self.worker.stop()
            self.worker.wait(500)
        event.accept()

    def showEvent(self, event):
        super().showEvent(event)
        try:
            # Connect signals for live VRAM check
            self.model_combo.currentIndexChanged.connect(self.update_vram_status)
            self.device_combo.currentIndexChanged.connect(self.update_vram_status)
            # Initial status update
            self.update_vram_status()
        except Exception:
            pass


if __name__ == "__main__":
    app = QApplication(sys.argv)
    win = WhisperGUI()
    win.show()
    sys.exit(app.exec())
