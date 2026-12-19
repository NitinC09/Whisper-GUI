import json
import os
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
RUNNER = ROOT / "whisper_ui" / "transcribe_runner.py"
FORMATS = "txt,srt,vtt,tsv,json"


def tone(folder: Path) -> Path:
    # a short silent file; needs ffmpeg
    path = folder / "tone name.wav"
    subprocess.run(["ffmpeg", "-nostdin", "-loglevel", "error", "-y", "-f", "lavfi",
                    "-i", "anullsrc=r=16000:cl=mono", "-t", "1", str(path)], check=True)
    return path


@unittest.skipUnless(shutil.which("ffmpeg"), "ffmpeg is needed")
class Runner(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.tmp = Path(self._tmp.name)
        self.audio = tone(self.tmp)

    def tearDown(self):
        self._tmp.cleanup()

    def run_runner(self, *args, env=None):
        return subprocess.run([sys.executable, str(RUNNER), "--audio", str(self.audio),
                               "--outdir", str(self.tmp / "out"), "--formats", FORMATS, *args],
                              capture_output=True, text=True, env={**os.environ, **(env or {})})

    def test_server_engine(self):
        seen = {}

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *a):
                pass

            def do_POST(self):
                body = self.rfile.read(int(self.headers["Content-Length"]))
                seen.update(path=self.path, auth=self.headers.get("Authorization"),
                            has_file=b'filename="tone name.wav"' in body)
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.end_headers()
                self.wfile.write(json.dumps({
                    "text": " Hi.", "language": "english",
                    "segments": [{"start": 0, "end": 1.5, "text": " Hi."}]}).encode())
        srv = HTTPServer(("127.0.0.1", 0), Handler)
        threading.Thread(target=srv.serve_forever, daemon=True).start()
        self.addCleanup(srv.server_close)
        self.addCleanup(srv.shutdown)
        r = self.run_runner("--backend", "server", "--model", "m",
                            "--endpoint", f"http://127.0.0.1:{srv.server_port}",
                            env={"WGUI_API_KEY": "k"})
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertEqual(seen["path"], "/v1/audio/transcriptions")
        self.assertEqual(seen["auth"], "Bearer k")
        self.assertTrue(seen["has_file"])
        out = self.tmp / "out"
        self.assertEqual(sorted(p.suffix for p in out.iterdir()),
                         [".json", ".srt", ".tsv", ".txt", ".vtt"])
        self.assertIn("Hi.", (out / "tone name.txt").read_text())

    def test_file_name_cannot_break_the_request(self):
        from whisper_ui import transcribe_runner as tr
        evil = self.tmp / 'a"b\r\nX-Evil: 1.wav'
        evil.write_bytes(b"x")
        body = tr.Multipart({"model": "m"}, "file", evil)
        data = b""
        while chunk := body.read(8192):
            data += chunk
        body.close()
        header = data.split(b"filename=")[1].split(b"\r\n")[0]
        self.assertNotIn(b"\n", header)
        self.assertNotIn(b'"b', header)
        self.assertEqual(header.count(b'"'), 2)
        self.assertEqual(len(data), body.length)

    def test_whisper_cpp_engine_with_a_fake_program(self):
        fake = self.tmp / "fake-cli"
        fake.write_text('#!/usr/bin/env python3\nimport sys, json\n'
                        'a = sys.argv; of = a[a.index("-of") + 1]\n'
                        'print("whisper_print_progress_callback: progress =  50%")\n'
                        'json.dump({"result": {"language": "nl"}, "transcription": '
                        '[{"offsets": {"from": 0, "to": 2000}, "text": " Hallo"}]}, '
                        'open(of + ".json", "w"))\n')
        fake.chmod(0o755)
        model = self.tmp / "ggml-fake.bin"
        model.write_bytes(b"x")
        r = self.run_runner("--backend", "cpp", "--model", str(model), "--cpp-exe", str(fake))
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertIn("Detected language: Dutch", r.stdout)
        self.assertEqual((self.tmp / "out" / "tone name.txt").read_text().strip(), "Hallo")


@unittest.skipIf(os.name == "nt", "process groups are POSIX")
class Stop(unittest.TestCase):
    def test_stop_ends_the_programs_the_runner_started(self):
        from whisper_ui import process
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            audio = tone(tmp)
            pidfile = tmp / "child.pid"
            fake = tmp / "slow-cli"
            wavfile = tmp / "wav.path"
            fake.write_text(
                f'#!/bin/sh\nwhile [ $# -gt 0 ]; do [ "$1" = "-f" ] && echo "$2" > {wavfile}; '
                f'shift; done\nsleep 300 &\necho $! > {pidfile}\nwait\n')
            fake.chmod(0o755)
            model = tmp / "ggml-fake.bin"
            model.write_bytes(b"x")
            events = []
            worker = process.ProcessWorker(
                [sys.executable, str(RUNNER), "--backend", "cpp", "--audio", str(audio),
                 "--outdir", str(tmp / "out"), "--formats", "txt", "--model", str(model),
                 "--cpp-exe", str(fake)], lambda kind, payload=None: events.append(kind))
            worker.start()
            for _ in range(100):
                if pidfile.exists() and pidfile.read_text().strip():
                    break
                time.sleep(0.1)
            child = int(pidfile.read_text())
            os.kill(child, 0)   # it is running
            worker.stop()
            worker.join(10)
            time.sleep(0.5)
            with self.assertRaises(ProcessLookupError):
                os.kill(child, 0)
            self.assertIn("done", events)
            # the runner's temporary folder with the converted audio is gone too
            self.assertFalse(Path(wavfile.read_text().strip()).parent.exists())


if __name__ == "__main__":
    unittest.main()
