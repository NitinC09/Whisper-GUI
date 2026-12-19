# Where API keys come from. They are never written to the settings file: a key
# is typed in (kept in memory), read from the shell's environment, or, if the
# user opts in, kept in the system keyring (Secret Service on Linux, Keychain
# on macOS, Credential Manager on Windows).
#
# A key only goes to the server it was meant for. The provider's own variable
# (OPENAI_API_KEY, ANTHROPIC_API_KEY) is read only when the address really is
# that provider's, over https; for any other address use the dedicated
# variables, which are meant for that one purpose.
from __future__ import annotations

import functools
import os
import urllib.request
from urllib.parse import urlparse, urlsplit, urlunsplit

SERVICE = "whisper-gui"
OFFICIAL = {"api.openai.com": "OPENAI_API_KEY", "api.anthropic.com": "ANTHROPIC_API_KEY"}
DEDICATED = {"server": "WHISPER_GUI_SERVER_KEY", "llm": "WHISPER_GUI_LLM_KEY"}


KEY_VARIABLES = {*DEDICATED.values(), *OFFICIAL.values()}


def _parts(endpoint: str):
    u = urlparse(endpoint if "//" in endpoint else f"//{endpoint}")
    try:
        return (u.hostname or "").lower(), u.port, u.scheme.lower()
    except ValueError:
        return "", None, ""


# a key sent over plain http to another machine can be read on the way
def sends_in_clear(endpoint: str) -> bool:
    host, _, scheme = _parts(endpoint)
    return scheme == "http" and host not in ("localhost", "::1") and not host.startswith("127.")


def env_names(slot: str, endpoint: str) -> list[str]:
    host, _, scheme = _parts(endpoint)
    names = [DEDICATED[slot]]
    # compared as a whole host name, never as a substring (api.openai.com.evil.net)
    if host in OFFICIAL and scheme == "https":
        names.append(OFFICIAL[host])
    return names


def from_env(slot: str, endpoint: str) -> str:
    for name in env_names(slot, endpoint):
        if value := os.environ.get(name, "").strip():
            return value
    return ""


def _account(slot: str, endpoint: str) -> str:
    # one entry per server, so a key saved for one is never offered to another
    host, port, _ = _parts(endpoint)
    return f"{slot}@{host}:{port}" if port else f"{slot}@{host}"


# asked once: the check talks to the desktop
@functools.cache
def keyring_available() -> bool:
    try:
        import keyring
        return getattr(keyring.get_keyring(), "priority", 0) > 0
    except Exception:
        return False


def get_stored(slot: str, endpoint: str) -> str:
    try:
        import keyring
        return keyring.get_password(SERVICE, _account(slot, endpoint)) or ""
    except Exception:
        return ""


def set_stored(slot: str, endpoint: str, key: str) -> bool:
    try:
        import keyring
        keyring.set_password(SERVICE, _account(slot, endpoint), key)
        return True
    except Exception:
        return False


def delete_stored(slot: str, endpoint: str) -> None:
    try:
        import keyring
        keyring.delete_password(SERVICE, _account(slot, endpoint))
    except Exception:
        pass


# can block (the keyring may ask to be unlocked), so call it off the UI thread
def resolve(typed: str, slot: str, endpoint: str, remember: bool) -> str:
    if typed.strip():
        if remember:
            set_stored(slot, endpoint, typed.strip())
        return typed.strip()
    if key := from_env(slot, endpoint):
        return key
    return get_stored(slot, endpoint) if remember else ""


# an address may carry a password or token (user:pass@host, ?token=...); only the
# plain address is ever written to the settings file
def plain_address(url: str) -> str:
    u = urlsplit(url)
    return urlunsplit((u.scheme, u.netloc.rsplit("@", 1)[-1], u.path, "", ""))


def has_secret(url: str) -> bool:
    return plain_address(url) != url.rstrip("#")


# urllib passes every header, keys included, on to wherever a redirect points.
# A request that carries a key therefore never follows a redirect to another
# server: it fails with the 3xx instead.
class _SameServerOnly(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        if _parts(newurl)[:2] != _parts(req.full_url)[:2] or \
                _parts(newurl)[2] != _parts(req.full_url)[2]:
            return None
        return super().redirect_request(req, fp, code, msg, headers, newurl)


_opener = urllib.request.build_opener(_SameServerOnly)


def open_url(req, timeout: float):
    return _opener.open(req, timeout=timeout)
