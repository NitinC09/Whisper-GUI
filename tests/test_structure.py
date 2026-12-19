import ast
import importlib
import pkgutil
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))


class Structure(unittest.TestCase):
    def test_every_module_imports(self):
        import whisper_ui
        names = [m.name for m in pkgutil.iter_modules(whisper_ui.__path__)]
        self.assertGreater(len(names), 8)
        for name in names:
            importlib.import_module(f"whisper_ui.{name}")

    def test_the_runner_script_is_where_the_command_expects_it(self):
        from whisper_ui import config
        self.assertTrue(config.RUNNER.is_file(), config.RUNNER)

    def test_nothing_needing_flet_is_imported_before_the_bootstrap_runs(self):
        tree = ast.parse((ROOT / "whisper_GUI.py").read_text())
        ensure = next(n.lineno for n in tree.body
                      if isinstance(n, ast.If) and "bootstrap.ensure" in ast.unparse(n))
        for node in tree.body:
            if isinstance(node, (ast.Import, ast.ImportFrom)) and node.lineno < ensure:
                module = node.module if isinstance(node, ast.ImportFrom) else node.names[0].name
                self.assertNotIn(module.split(".")[0], {"flet", "whisper_ui"}, node.lineno)

    def test_the_entry_script_keeps_its_uv_header(self):
        head = (ROOT / "whisper_GUI.py").read_text().split("from __future__")[0]
        self.assertIn("# dependencies = []", head)
        self.assertIn("# /// script", head)


if __name__ == "__main__":
    unittest.main()
