# Fixed lists and texts the views are built from: engines, formats, hover tips,
# the sidebar sections. Data only, so they can later be made configurable.
from __future__ import annotations

import flet as ft

TASKS = ["transcribe", "translate"]
OUTPUT_FORMATS = ["txt", "vtt", "srt", "tsv", "json", "all"]
STRIP_EXTS = OUTPUT_FORMATS[:-1] + ["doc", "docx", "pdf", "csv", "mp3", "wav", "mp4"]
MEDIA_FILTER = [("Audio and video", [(1, "audio/*"), (1, "video/*")]),
                ("All files", [(0, "*")])]
MEDIA_EXTS = ["wav", "mp3", "m4a", "flac", "ogg", "mkv", "mp4", "webm"]
ENGINES = {"whisper": "Whisper", "faster": "faster-whisper",
           "cpp": "whisper.cpp", "server": "Server"}
ENGINE_NOTES = {
    "whisper": "OpenAI Whisper: official models or your own .pt files.",
    "faster": "faster-whisper (CTranslate2): quicker and lighter on VRAM.",
    "cpp": "A whisper.cpp program with a ggml model file; no Python needed.",
    "server": "A local server with an OpenAI-style audio API. The audio file is "
              "uploaded to the address below.",
}
FW_SIZES = ["tiny", "base", "small", "medium", "large-v3", "turbo", "distil-large-v3"]
FW_COMPUTE = ["auto", "float16", "int8", "int8_float16", "float32"]
MODEL_PT = [("Whisper model", [(0, "*.pt")]), ("All files", [(0, "*")])]
MODEL_GGML = [("ggml model", [(0, "*.bin"), (0, "*.gguf")]), ("All files", [(0, "*")])]
# what a remote visitor may not change: where keys and files are sent
OWNER_ONLY = {"srv_endpoint"}
# short hints on hover, only for options whose name alone does not explain them
TIPS = {
    "outdir": "Leave blank to save next to the input file",
    "outname": "Leave blank to use the input file's name",
    "model_dir": "Where Whisper keeps its model files",
    "fw_model": "A model name, or the path to a CTranslate2 model folder",
    "cpp_exe": "The whisper.cpp program, usually whisper-cli",
    "srv_endpoint": "The server's base address, usually ending in /v1",
    "srv_model": "The model id exactly as the server names it",
    "temperature": "Randomness while decoding. 0 is the most predictable",
    "beam_size": "Candidates kept while decoding. More is slower, often more accurate",
    "best_of": "Candidates tried when sampling with a temperature above 0",
    "patience": "How long beam search keeps looking. Above 1 is slower",
    "prompt": "Names or terms Whisper should spell this way",
    "threads": "CPU threads to use. Blank lets Whisper decide",
    "extra": "Passed to whisper as they are, after everything above",
    "word_ts": "Timing for every word. Slower",
    "cond_prev": "Uses the text so far as context. Turn off if lines start repeating",
    "fp16": "Half precision, faster on a GPU. Turn off on a CPU",
    "verbose": "Print each line as it is decoded",
    "drop_wordless": "Removes lines like *** or music notes from the files",
    "llm_unload": "Unloads the model from memory when translation ends",
    "llm_batch": "How many lines go in one request",
    "llm_seconds": "How many seconds of audio go in one request",
    "fw_compute": "Number precision. Auto is float16 on a GPU, int8 on a CPU",
    "device": "The hardware that runs the model",
}
SEND_PER = {"lines": "Lines", "time": "Seconds"}
# ==========================================================
#  App
# ==========================================================
SECTIONS = [  # id, label, icon
    ("input", "Input", ft.Icons.INSERT_DRIVE_FILE_OUTLINED),
    ("model", "Model", ft.Icons.MEMORY),
    ("export", "Export", ft.Icons.FOLDER_OPEN_OUTLINED),
    ("adv", "Advanced", ft.Icons.TUNE),
    ("set", "Settings", ft.Icons.SETTINGS_OUTLINED),
]
SUBTITLES = {
    "input": "Choose the audio or video to transcribe",
    "model": "What to run, in which language and on which device",
    "export": "Where the results go and in which format",
    "adv": "Decoding and extra arguments",
    "set": "Whisper location",
}
