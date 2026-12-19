import asyncio
import sys
import tempfile
import time
import unittest
from pathlib import Path
from unittest import mock
from unittest.mock import MagicMock

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from whisper_ui import filebrowser


def page():
    p = MagicMock()
    p.run_task = lambda fn, *args: asyncio.ensure_future(fn(*args))
    return p


def listing_of(p):
    dialog = p.show_dialog.call_args[0][0]
    return dialog.content.content.controls[2]


async def settle(p, text=None):
    for _ in range(100):
        await asyncio.sleep(0.05)
        if p.show_dialog.called and listing_of(p).controls and (text is None or any(
                getattr(c.title, "value", "") == text for c in listing_of(p).controls)):
            return
    raise AssertionError("the folder never listed")


class Browser(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.dir = Path(tempfile.mkdtemp())
        (self.dir / "sub").mkdir()
        (self.dir / "a.mp3").write_bytes(b"x" * 2048)
        (self.dir / "b.txt").write_text("no")
        (self.dir / ".hidden.mp3").write_bytes(b"x")

    async def test_lists_folders_first_with_sizes_and_filters(self):
        p = page()
        task = asyncio.ensure_future(filebrowser.pick(p, "t", start=str(self.dir), exts=["mp3"]))
        await settle(p, "a.mp3")
        titles = [c.title.value for c in listing_of(p).controls]
        self.assertEqual(titles, ["sub", "a.mp3"])
        sizes = [c.subtitle.value if c.subtitle else None for c in listing_of(p).controls]
        self.assertEqual(sizes, [None, "2.0 KB"])
        task.cancel()

    async def test_a_slow_folder_does_not_freeze_the_window(self):
        p = page()
        real = Path.iterdir

        def slow(path):
            time.sleep(0.6)   # a network share
            return real(path)

        ticks = []

        async def ticker():
            while True:
                ticks.append(1)
                await asyncio.sleep(0.05)

        beat = asyncio.ensure_future(ticker())
        with mock.patch.object(Path, "iterdir", slow):
            task = asyncio.ensure_future(filebrowser.pick(p, "t", start=str(self.dir), exts=["mp3"]))
            await settle(p, "a.mp3")
        beat.cancel()
        task.cancel()
        # a blocked loop would have managed only a tick or two in 0.6 s
        self.assertGreater(len(ticks), 6)

    async def test_the_latest_click_wins(self):
        p = page()
        other = self.dir / "sub"
        (other / "inner.mp3").write_bytes(b"x")
        real = Path.iterdir

        def slow_first(path):
            if path == self.dir:
                time.sleep(0.5)
            return real(path)

        with mock.patch.object(Path, "iterdir", slow_first):
            task = asyncio.ensure_future(filebrowser.pick(p, "t", start=str(self.dir), exts=["mp3"]))
            await asyncio.sleep(0.1)
            dialog = p.show_dialog.call_args[0][0]
            row = dialog.content.content.controls[0]
            path_box = row.controls[-1]
            path_box.value = str(other)
            path_box.on_submit(None)       # the user typed another folder while the first loads
            await settle(p, "inner.mp3")
            await asyncio.sleep(0.7)       # the slow first answer arrives late
        self.assertEqual([c.title.value for c in listing_of(p).controls], ["inner.mp3"])
        task.cancel()


if __name__ == "__main__":
    unittest.main()
