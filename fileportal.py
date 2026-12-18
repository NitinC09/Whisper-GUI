# Native file and folder dialogs through the xdg-desktop-portal (Linux).
# The portal shows the desktop's own dialog (GTK, KDE, ...), also inside a
# Flatpak or Snap. Other platforms, or a session without a portal, raise
# Unavailable so the caller falls back to Flet's FilePicker.
from __future__ import annotations

import asyncio
import sys
import uuid
from pathlib import Path
from urllib.parse import unquote, urlparse

BUS = "org.freedesktop.portal.Desktop"
PATH = "/org/freedesktop/portal/desktop"
IFACE = "org.freedesktop.portal.FileChooser"
REQUEST = "org.freedesktop.portal.Request"

Filter = tuple[str, list[tuple[int, str]]]  # (name, [(0 glob | 1 mime, pattern)])


class Unavailable(Exception):
    pass


async def pick(title: str, *, directory: bool = False, start: str | None = None,
               filters: list[Filter] | None = None) -> str | None:
    # None means the user cancelled; that must not trigger the fallback
    if sys.platform != "linux":
        raise Unavailable("not Linux")
    try:
        from dbus_fast import BusType, Message, MessageType, Variant
        from dbus_fast.aio import MessageBus
    except ImportError as e:
        raise Unavailable("dbus-fast is not installed") from e

    try:
        bus = await MessageBus(bus_type=BusType.SESSION).connect()
    except Exception as e:
        raise Unavailable(f"no session bus: {e}") from e

    try:
        async def call(**kw):
            reply = await bus.call(Message(destination=BUS, path=PATH, **kw))
            if reply.message_type == MessageType.ERROR:
                raise Unavailable(f"{reply.error_name}: {reply.body}")
            return reply

        version = (await call(interface="org.freedesktop.DBus.Properties",
                              member="Get", signature="ss",
                              body=[IFACE, "version"])).body[0].value
        if directory and version < 3:
            raise Unavailable("portal too old to pick folders")

        token = "wg" + uuid.uuid4().hex
        sender = bus.unique_name[1:].replace(".", "_")
        expected = {f"{PATH}/request/{sender}/{token}"}
        loop = asyncio.get_running_loop()
        done: asyncio.Future = loop.create_future()

        def on_message(msg):
            if (msg.message_type == MessageType.SIGNAL and msg.interface == REQUEST
                    and msg.member == "Response" and msg.path in expected
                    and not done.done()):
                done.set_result(msg.body)

        # Listen before asking: the dialog can answer before the call returns.
        bus.add_message_handler(on_message)
        await bus.call(Message(
            destination="org.freedesktop.DBus", path="/org/freedesktop/DBus",
            interface="org.freedesktop.DBus", member="AddMatch", signature="s",
            body=[f"type='signal',interface='{REQUEST}',member='Response'"]))

        options = {"handle_token": Variant("s", token),
                   "multiple": Variant("b", False)}
        if directory:
            options["directory"] = Variant("b", True)
        if filters:
            options["filters"] = Variant(
                "a(sa(us))", [[name, [[kind, pat] for kind, pat in pats]]
                              for name, pats in filters])
        if start and Path(start).is_dir():
            options["current_folder"] = Variant(
                "ay", str(start).encode() + b"\0")

        handle = (await call(interface=IFACE, member="OpenFile",
                             signature="ssa{sv}",
                             body=["", title, options])).body[0]
        expected.add(handle)

        code, results = await done
        if code != 0:  # 1 = cancelled, 2 = ended some other way
            return None
        uris = results["uris"].value
        return unquote(urlparse(uris[0]).path) if uris else None
    finally:
        bus.disconnect()
