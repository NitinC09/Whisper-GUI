import os
import sys
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from whisper_ui import apikeys


class Env(unittest.TestCase):
    def test_official_variable_only_for_the_real_host(self):
        self.assertIn("OPENAI_API_KEY", apikeys.env_names("server", "https://api.openai.com/v1"))
        for url in ("https://api.openai.com.evil.net/v1", "http://api.openai.com/v1",
                    "http://localhost:1234/v1", "https://evil.net/api.openai.com"):
            self.assertEqual(apikeys.env_names("server", url), ["WHISPER_GUI_SERVER_KEY"], url)

    def test_other_slots_use_their_own_variable(self):
        self.assertEqual(apikeys.env_names("llm", "http://localhost:1234/v1"),
                         ["WHISPER_GUI_LLM_KEY"])
        self.assertIn("ANTHROPIC_API_KEY", apikeys.env_names("llm", "https://api.anthropic.com"))

    def test_the_openai_key_is_not_sent_to_another_server(self):
        with mock.patch.dict(os.environ, {"OPENAI_API_KEY": "sk-real"}):
            self.assertEqual(apikeys.from_env("server", "http://localhost:8080/v1"), "")
            self.assertEqual(apikeys.from_env("server", "https://api.openai.com/v1"), "sk-real")

    def test_typed_key_wins_and_is_not_stored_unless_asked(self):
        with mock.patch.object(apikeys, "set_stored") as store:
            self.assertEqual(apikeys.resolve(" typed ", "llm", "http://h/v1", False), "typed")
            store.assert_not_called()
            apikeys.resolve("typed", "llm", "http://h/v1", True)
            store.assert_called_once()


class Redirect(unittest.TestCase):
    def test_a_key_is_not_sent_on_to_another_server(self):
        import threading
        import urllib.error
        import urllib.request
        from http.server import BaseHTTPRequestHandler, HTTPServer
        seen = {}

        class Other(BaseHTTPRequestHandler):
            def log_message(self, *a):
                pass

            def do_GET(self):
                seen["auth"] = self.headers.get("Authorization")
                self.send_response(200)
                self.end_headers()
        other = HTTPServer(("127.0.0.1", 0), Other)

        class Configured(BaseHTTPRequestHandler):
            def log_message(self, *a):
                pass

            def do_GET(self):
                self.send_response(307)
                self.send_header("Location", f"http://localhost:{other.server_port}/x")
                self.end_headers()
        configured = HTTPServer(("127.0.0.1", 0), Configured)
        for srv in (other, configured):
            threading.Thread(target=srv.serve_forever, daemon=True).start()
            self.addCleanup(srv.server_close)
            self.addCleanup(srv.shutdown)
        req = urllib.request.Request(f"http://127.0.0.1:{configured.server_port}/",
                                     headers={"Authorization": "Bearer SECRET"})
        with self.assertRaises(urllib.error.HTTPError):
            apikeys.open_url(req, 5)
        self.assertEqual(seen, {})


class Clear(unittest.TestCase):
    def test_plain_http_to_another_machine_is_flagged(self):
        for url in ("http://192.168.1.5:1234/v1", "http://example.com/v1", "http://myhost/v1"):
            self.assertTrue(apikeys.sends_in_clear(url), url)
        for url in ("http://localhost:1234/v1", "http://127.0.0.1:8080/v1", "http://[::1]:80/v1",
                    "https://example.com/v1"):
            self.assertFalse(apikeys.sends_in_clear(url), url)


class Address(unittest.TestCase):
    def test_a_lookalike_address_is_not_the_provider(self):
        for url in ("https://api.openai.com@evil.net/v1", "https://api.openai.com./v1",
                    "https://api-openai.com/v1", "https://evil.net/?h=api.openai.com"):
            self.assertEqual(apikeys.env_names("server", url), ["WHISPER_GUI_SERVER_KEY"], url)

    def test_children_do_not_inherit_the_key_variables(self):
        self.assertTrue({"OPENAI_API_KEY", "WHISPER_GUI_LLM_KEY"} <= apikeys.KEY_VARIABLES)

    def test_secrets_are_removed(self):
        self.assertEqual(apikeys.plain_address("http://u:p@host:80/v1?token=x"),  # secrets-check: ignore
                         "http://host:80/v1")
        self.assertTrue(apikeys.has_secret("http://u:p@host/v1"))  # secrets-check: ignore
        self.assertFalse(apikeys.has_secret("http://localhost:1234/v1"))


if __name__ == "__main__":
    unittest.main()
