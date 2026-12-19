# What Whisper knows about itself (its languages and official models), read
# from its source files. Importing the package loads all of PyTorch, 1.7 s of
# the app's 1.9 s start, and the window never runs Whisper itself: the
# transcribing happens in a separate program.
from __future__ import annotations

import ast
import functools
import importlib.util
from pathlib import Path


@functools.cache
def package_dir() -> Path | None:
    # only the top-level name: find_spec("whisper.tokenizer") would import the package
    try:
        spec = importlib.util.find_spec("whisper")
    except (ImportError, ValueError):
        return None
    return Path(spec.origin).parent if spec and spec.origin else None


def installed() -> bool:
    return package_dir() is not None


def _table(filename: str, name: str) -> dict[str, str]:
    root = package_dir()
    if root is None:
        return {}
    try:
        tree = ast.parse((root / filename).read_text(encoding="utf-8"))
        for node in tree.body:
            if (isinstance(node, ast.Assign) and isinstance(node.value, ast.Dict)
                    and any(isinstance(t, ast.Name) and t.id == name for t in node.targets)):
                table = ast.literal_eval(node.value)
                if isinstance(table, dict) and all(isinstance(v, str) for v in table.values()):
                    return table
    except (OSError, SyntaxError, ValueError):
        pass
    # the files changed shape in a newer Whisper: import it, slow but right
    try:
        import whisper
        from whisper import tokenizer
        return dict({"_MODELS": getattr(whisper, "_MODELS", {}),
                     "LANGUAGES": getattr(tokenizer, "LANGUAGES", {})}[name])
    except Exception:
        return {}


@functools.cache
def languages() -> dict[str, str]:
    """Code to lower-case name: {"en": "english", ...}."""
    return _table("tokenizer.py", "LANGUAGES")


@functools.cache
def models() -> dict[str, str]:
    """Official model name to download URL."""
    return _table("__init__.py", "_MODELS")
