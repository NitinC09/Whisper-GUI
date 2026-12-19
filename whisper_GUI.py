#!/usr/bin/env python3
# /// script
# requires-python = ">=3.13"
# dependencies = []
# ///
# The GUI: a sidebar with a bottom dock that holds Execute, progress and the
# output log. Runs the whisper CLI, or one of the other engines.
# Desktop: `uv run whisper_GUI.py`; from a phone or another PC:
# `uv run whisper_GUI.py --web` and open the printed URL.
# The block above makes uv treat this file as a script with no packages, so it
# does not install the project first: bootstrap.py does, with a progress window.
from __future__ import annotations

import argparse
import os
import secrets
import sys

from whisper_ui import bootstrap

# before the first third-party import: on a fresh clone nothing is installed yet
if __name__ == "__main__":
    bootstrap.ensure(__file__)

import flet as ft

from whisper_ui.app import App
from whisper_ui.theme import BG, GAP, MUTED


LOOPBACK = {"127.0.0.1", "::1", "localhost"}


# for a page that other machines can reach: nothing is shown until the access
# token printed in the terminal is entered
def lock_screen(page: ft.Page, token: str, on_ok):
    page.theme_mode = ft.ThemeMode.DARK
    page.bgcolor = BG
    box = ft.TextField(label="Access token", password=True, can_reveal_password=True,
                       autofocus=True, width=360)
    msg = ft.Text("", color=ft.Colors.RED_300)

    async def check(_):
        if secrets.compare_digest(box.value.strip().encode(), token.encode()):
            page.controls.clear()
            page.update()
            on_ok()
        else:
            msg.value = "Wrong token"
            box.value = ""
            page.update()
    box.on_submit = check
    page.add(ft.Container(ft.Column(
        [ft.Text("Whisper GUI", size=20, weight=ft.FontWeight.W_600),
         ft.Text("Enter the access token shown in the terminal.", color=MUTED),
         box, ft.FilledButton("Open", on_click=check), msg], spacing=GAP),
        padding=40))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--web", action="store_true",
                    help="serve in a browser instead of opening a window")
    # bound to this machine unless asked
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8550)
    args = ap.parse_args()
    remote = args.web and args.host not in LOOPBACK
    token = os.environ.get("WHISPER_GUI_TOKEN") or secrets.token_urlsafe(16)

    async def start(page: ft.Page):
        if remote:
            lock_screen(page, token, lambda: App(page, locked=True))
        else:
            App(page)

    if args.web:
        if remote:
            print(f"Access token: {token}\n"
                  "The page is served over plain HTTP: only use it on a network you trust.\n"
                  "Choosing programs and extra arguments is turned off for remote visitors.",
                  file=sys.stderr)
        ft.run(start, view=ft.AppView.WEB_BROWSER, host=args.host, port=args.port)
    else:
        ft.run(start)


if __name__ == "__main__":
    main()
