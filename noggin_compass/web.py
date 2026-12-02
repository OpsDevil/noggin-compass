"""A page for a browser in the home network: the live picture, where the head is and whether to
turn it, the thermometers, sleep outside the crib, and the chart. It lays out what the bot says in
its own way, but every sentence, number and picture on it comes from the same functions as in
Telegram, so the two never disagree.

There is no password: anyone who can reach the port sees the camera and can press the buttons. It
is meant for a home network, never for a port opened to the internet. Standard library only."""

from __future__ import annotations

import base64
import contextlib
import json
import logging
import re
import socket
import socketserver
import threading
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

from .config import Config
from .i18n import get_language, t
from .notify import PHOTO_COMMANDS, Notifier, camera_photo, command_name, photo_caption
from .preview import Frame
from .report import fmt_duration
from .telegram import Photo, Reply
from .thermometer import battery_percent, label, stale, tip_lines, tips

log = logging.getLogger("noggin_compass")

PAGE = Path(__file__).with_name("web.html")
MAX_BODY = 4096
MAX_DATA = 64  # bytes of button data: Telegram allows no more, so no real button has more
DAY = re.compile(r"recent|\d{4}-\d{2}-\d{2}")
# Words the page itself needs; everything else on it is the bot's own text.
PAGE_TEXTS = (
    "bot.no_data", "web.marked", "web.offline", "web.climate", "web.naps", "web.naps_just", "web.naps_time",
    "web.from", "web.to", "web.add", "web.save", "web.cancel", "web.sure", "web.naps_empty",
    "nap.btn.sleep", "nap.btn.wake", "nap.btn.change", "nap.btn.delete", "climate.btn_off",
)


def answer(reply: str | Reply | Photo | None) -> dict:
    """What the page shows for a reply of the bot. {} for a button that does nothing, as in
    Telegram: the message stays as it was."""
    if reply is None:
        return {}
    if isinstance(reply, Photo):
        image = f"data:{reply.content_type};base64,{base64.b64encode(reply.image).decode()}"
        return {"text": reply.caption, "image": image, "buttons": _buttons(reply.buttons)}
    reply = reply if isinstance(reply, Reply) else Reply(reply)
    return {"text": reply.text, "buttons": _buttons(reply.buttons)}


def _buttons(rows: list[list[tuple[str, str]]]) -> list[list[dict]]:
    return [[{"label": label, "data": data} for label, data in row] for row in rows]


class FrameCache:
    """The latest frame as JPEG, made once however many browsers ask for it."""

    def __init__(self, cfg: Config):
        self.cfg = cfg
        self._lock = threading.Lock()
        self._frame: Frame | None = None
        self._jpegs: dict[bool, bytes | None] = {}

    def jpeg(self, frame: Frame, marked: bool) -> bytes | None:
        with self._lock:
            if frame is not self._frame:
                self._frame, self._jpegs = frame, {}
            if marked not in self._jpegs:
                photo = camera_photo(frame, self.cfg, marked)
                self._jpegs[marked] = None if photo is None else photo.image
            return self._jpegs[marked]


class WebPage:
    def __init__(self, notifier: Notifier, host: str | None, port: int):
        self.notifier = notifier
        self.cfg = notifier.cfg
        self.host = host or ""
        self.port = port
        self.frames = FrameCache(notifier.cfg)
        # The page can do what the bot's buttons do, and the commands it sends with times in them.
        self.commands = tuple(name for name in notifier.commands if name not in PHOTO_COMMANDS)
        self._server: _Server | None = None

    def start(self) -> None:
        """A port that is taken is said in the log, and the program goes on watching without the
        page: the camera matters more."""
        try:
            family, address = _listen_address(self.host, self.port)
            self._server = _Server(address, family, self)
        except OSError as error:
            log.warning(t("web.failed", port=self.port, error=error))
            return
        self.port = self._server.server_address[1]
        threading.Thread(target=self._server.serve_forever, name="web", daemon=True).start()
        log.info(t("web.started", url=f"http://{self.host or socket.gethostname()}:{self.port}"))

    def stop(self) -> None:
        if self._server is not None:
            self._server.shutdown()
            self._server.server_close()

    def html(self) -> bytes:
        hours = f"{self.cfg.thermometers.cold.mute_hours:g}"
        setup = {
            "text": {key: t(key) for key in PAGE_TEXTS},
            "quick": [{"label": label, "data": data} for label, data in self.notifier.naps.quick_buttons()],
            "mute": {"label": t("web.mute", hours=hours), "data": f"climate:mute:{hours}"},
            "unmute": t("bot.cmd.unmute"),
        }
        # Inside <script>, only "</" could end it early.
        data = json.dumps(setup, ensure_ascii=False).replace("</", "<\\/")
        page = PAGE.read_text(encoding="utf-8")
        return page.replace("{{lang}}", get_language()).replace("{{setup}}", data).encode()

    def state(self) -> dict:
        """What changes every second: the frame and what /now says."""
        frame = self.notifier.frame
        now = self.notifier.now()
        return {
            "frame": None if frame is None else frame.time.isoformat(),
            "caption": "" if frame is None else photo_caption(frame),
            "now": {
                "side": None if now.side is None else now.side.value,
                "head": now.head,
                "silent": now.silent,
                "balance": now.balance,
                "left": now.left,
                "right": now.right,
                "turn": now.turn,
                "due": now.due,
                "asleep": now.asleep,
            },
            "climate": self.climate(),
        }

    def climate(self) -> dict | None:
        """A tile per thermometer from the readings /now and the picture show, and the alarm's
        own lines and tips, word for word."""
        thermometers = self.cfg.thermometers
        devices = thermometers.devices
        if not devices:
            return None
        readings = self.notifier.climate_readings()
        now = self.notifier.clock()
        tiles = []
        for device in devices:
            tile = {"name": label(device, len(devices))}
            reading = readings.get(device.address)
            if reading is not None:
                limits = device.limits_from(thermometers.limits)
                old = stale(reading, now, thermometers.every_minutes)
                # What is off for a baby's sleep, to colour the tile; an old reading may be over.
                off = [] if old else [kind for kind, _ in tips(reading, limits)]
                if not old and reading.temperature < limits.cold_below and "cold" not in off:
                    off.append("cold")
                battery = None
                if reading.battery < thermometers.low_battery_volts:
                    battery = t("thermo.battery_low_one") if len(devices) == 1 else t("thermo.battery_low", name=tile["name"])
                tile.update(
                    temperature=f"{reading.temperature:.1f}",
                    details=t("web.reading_details", humidity=reading.humidity,
                              percent=battery_percent(reading.battery)),
                    ago=t("web.ago", ago=fmt_duration((now - reading.time).total_seconds())) if old else None,
                    off=off,
                    battery=battery,
                )
            tiles.append(tile)
        watch = self.notifier.climate
        muted, ringing = watch.controls() if watch is not None else (False, False)
        return {
            "tiles": tiles,
            "status": [] if watch is None else watch.status_lines(),
            "tips": tip_lines(devices, readings, thermometers.limits, now, thermometers.every_minutes),
            "alarm": watch is not None,  # the alarm runs with the program, not in a recorded video
            "muted": muted,
            "ringing": ringing,
        }

    def naps(self) -> dict:
        return {"entries": self.notifier.naps.entries()}

    def history(self, day: str) -> dict:
        """The /chart picture for the last 24 hours or a day, with its day buttons as tabs, and for
        the last 24 hours what /sleep says."""
        result = answer(self.notifier.press(f"chart:{day}"))
        result["tabs"] = [
            {"label": button["label"], "day": button["data"].removeprefix("chart:")}
            for row in result.pop("buttons", [])
            for button in row
        ]
        if day == "recent":
            result["sleep"] = self.notifier.sleep_text()
        return result

    def command(self, text: str) -> dict:
        if command_name(text).removeprefix("/") not in self.commands:
            return {}
        return answer(self.notifier.handle_command(text))

    def press(self, data: str) -> dict:
        if len(data.encode()) > MAX_DATA:
            return {}
        return answer(self.notifier.press(data))


def _listen_address(host: str, port: int) -> tuple[int, tuple]:
    """No host: every network of this computer, IPv6 and IPv4 alike."""
    family, _, _, _, address = socket.getaddrinfo(
        host or None, port, type=socket.SOCK_STREAM, flags=socket.AI_PASSIVE
    )[0]
    return family, address


class _Server(ThreadingHTTPServer):
    daemon_threads = True

    def __init__(self, address: tuple, family: int, page: WebPage):
        self.address_family = family
        self.page = page
        super().__init__(address, _Handler)

    def server_bind(self) -> None:
        if self.address_family == socket.AF_INET6:
            # IPv4 too: a name like mac-mini.local has both addresses, and a browser may use either.
            with contextlib.suppress(OSError, AttributeError):
                self.socket.setsockopt(socket.IPPROTO_IPV6, socket.IPV6_V6ONLY, 0)
        # Not HTTPServer.server_bind: it looks the address up in DNS, which can take seconds.
        socketserver.TCPServer.server_bind(self)
        self.server_name, self.server_port = self.page.host, self.server_address[1]


class _Handler(BaseHTTPRequestHandler):
    server: _Server

    def do_GET(self) -> None:
        url = urlsplit(self.path)
        page = self.server.page
        if url.path == "/":
            self._send(HTTPStatus.OK, page.html(), "text/html; charset=utf-8")
        elif url.path == "/api/state":
            self._json(page.state())
        elif url.path == "/api/naps":
            self._json(page.naps())
        elif url.path == "/api/history":
            day = parse_qs(url.query).get("day", ["recent"])[0]
            if DAY.fullmatch(day):
                self._json(page.history(day))
            else:
                self._send(HTTPStatus.BAD_REQUEST, b"", "text/plain")
        elif url.path == "/frame.jpg":
            frame = page.notifier.frame
            marked = parse_qs(url.query).get("marked", ["1"])[0] != "0"
            jpeg = None if frame is None else page.frames.jpeg(frame, marked)
            if jpeg is None:
                self._send(HTTPStatus.NOT_FOUND, b"", "text/plain")
            else:
                self._send(HTTPStatus.OK, jpeg, "image/jpeg")
        else:
            self._send(HTTPStatus.NOT_FOUND, b"", "text/plain")

    def do_POST(self) -> None:
        page = self.server.page
        routes = {"/api/command": ("text", page.command), "/api/press": ("data", page.press)}
        route = routes.get(urlsplit(self.path).path)
        if route is None:
            self._send(HTTPStatus.NOT_FOUND, b"", "text/plain")
            return
        # JSON only: another site open in the same browser cannot send that without asking first,
        # so it cannot press the buttons from there.
        if self.headers.get_content_type() != "application/json":
            self._send(HTTPStatus.UNSUPPORTED_MEDIA_TYPE, b"", "text/plain")
            return
        try:
            length = int(self.headers.get("Content-Length", 0))
        except ValueError:
            length = -1
        if not 0 < length <= MAX_BODY:
            self._send(HTTPStatus.BAD_REQUEST, b"", "text/plain")
            return
        try:
            body = json.loads(self.rfile.read(length))
            value = body[route[0]] if isinstance(body, dict) else None
        except (ValueError, KeyError):
            value = None
        if not isinstance(value, str):
            self._send(HTTPStatus.BAD_REQUEST, b"", "text/plain")
            return
        try:
            result = route[1](value)
        except Exception:
            log.exception(t("web.request_failed"))
            self._json({"text": t("tg.command_failed"), "buttons": []}, HTTPStatus.INTERNAL_SERVER_ERROR)
            return
        self._json(result)

    def _json(self, data: dict, status: HTTPStatus = HTTPStatus.OK) -> None:
        self._send(status, json.dumps(data, ensure_ascii=False).encode(), "application/json; charset=utf-8")

    def _send(self, status: HTTPStatus, body: bytes, content_type: str) -> None:
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        with contextlib.suppress(BrokenPipeError, ConnectionResetError):  # the tab was closed
            self.wfile.write(body)

    def handle_one_request(self) -> None:
        try:
            super().handle_one_request()
        except (BrokenPipeError, ConnectionResetError):
            pass
        except Exception:
            log.exception(t("web.request_failed"))

    def log_message(self, format: str, *args) -> None:
        pass  # a line per request, every second, would bury the program's own log
