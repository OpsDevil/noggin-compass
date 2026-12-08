"""A page for a browser in the home network: the live picture, where the head is and whether to
turn it, the thermometers, sleep outside the crib, and the chart. It lays out what the bot says in
its own way, but every sentence, number and picture on it comes from the same functions as in
Telegram, so the two never disagree.

There is no password: anyone who can reach the port sees the camera and can press the buttons. It
is meant for a home network, never for a port opened to the internet. Standard library only."""

from __future__ import annotations

import base64
import contextlib
import gzip
import json
import logging
import re
import socket
import socketserver
import threading
import time
from collections import OrderedDict, defaultdict
from datetime import date, datetime, timedelta
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

from .chart import DAYS_SHOWN, bar, day_label, legend
from .config import Config
from .head import Side, side_label
from .i18n import get_language, t
from .notify import PHOTO_COMMANDS, Notifier, camera_photo, command_name, photo_caption
from .preview import Frame
from .report import fmt_duration, parse_day_start
from .sleep import Minute, minute_motion, shared
from .snapshots import Snapshots
from .storage import Storage
from .telegram import Photo, Reply
from .thermometer import STALE_POLLS, battery_percent, label, stale, tip_lines, tips
from .tracker import Segment

log = logging.getLogger("noggin_compass")

PAGE = Path(__file__).with_name("web.html")
# The page's script and style, next to it in the package.
FILES = {"/web.js": ("web.js", "text/javascript; charset=utf-8"), "/web.css": ("web.css", "text/css; charset=utf-8")}
MAX_BODY = 4096
MAX_DATA = 64  # bytes of button data: Telegram allows no more, so no real button has more
DAY = re.compile(r"recent|\d{4}-\d{2}-\d{2}")
SECONDS = re.compile(r"\d{1,11}")
# Times go to the page as seconds of this computer's wall clock, so the page shows the hours the
# bot says whatever time zone the browser is set to.
EPOCH = datetime(1970, 1, 1)
FIRST_DAY = date(1970, 1, 2)  # the first day whose start has wall seconds in every time zone
# A saved frame narrow enough to flick through while the timeline is dragged, and the full one.
WIDTHS = {"small": 800, "full": 1600}
# Pictures of saved frames kept made, for going back and forth over the same minutes.
KEPT_BYTES = 48 * 1024 * 1024
# Pictures drawn at once for all browsers together: the camera's own work comes first.
RENDERS = threading.BoundedSemaphore(2)
# How long a made timeline is given out again, however many browsers ask: the last 24 hours move
# on every minute. Sleep logged or changed, in the bot or on the page, drops it at once.
TIMELINE_SECONDS = 20
# The per-day panel changes slowly and costs the most to make.
DAYS_SECONDS = 120
KEPT_SECONDS = max(TIMELINE_SECONDS, DAYS_SECONDS)
GZIP_FROM = 4096  # bytes of JSON worth compressing
# One letter per minute of the timeline's movement row, as sleep.minute_motion found the minute.
MINUTE_LETTERS = {Minute.STILL: "s", Minute.RESTLESS: "r", Minute.OUT: "o", Minute.MISSING: "m"}
# Words the page itself needs; everything else on it is the bot's own text.
PAGE_TEXTS = (
    "bot.no_data", "chart.head", "chart.sleep", "chart.days", "climate.btn_off",
    "nap.btn.sleep", "nap.btn.wake", "nap.btn.change", "nap.btn.delete",
    "web.marked", "web.offline", "web.climate", "web.naps", "web.naps_add", "web.naps_just", "web.naps_time",
    "web.from", "web.to", "web.add", "web.save", "web.cancel", "web.sure", "web.naps_empty", "web.ago",
    "web.live", "web.on_side", "web.prev", "web.next", "web.play", "web.pause", "web.speed", "web.zoom_in",
    "web.zoom_out", "web.pick_day", "web.hint", "web.motion", "web.temperature", "web.frames", "web.still",
    "web.restless", "web.asleep_crib", "web.asleep_outside", "web.awake", "web.no_frame_near",
    "web.no_frames", "web.no_frames_here", "web.prev_change", "web.next_change", "web.segment",
    "web.frame_at", "web.keys",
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


def wall(moment: datetime) -> int:
    return round((moment - EPOCH).total_seconds())


def moment(seconds: int) -> datetime:
    return EPOCH + timedelta(seconds=seconds)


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
                with RENDERS:
                    photo = camera_photo(frame, self.cfg, marked)
                self._jpegs[marked] = None if photo is None else photo.image
            return self._jpegs[marked]


class SavedFrames:
    """The saved frames the timeline shows, each drawn by the same camera_photo as the live one,
    and the last pictures kept, as a finger goes back and forth over the same minutes."""

    def __init__(self, cfg: Config):
        self.cfg = cfg
        self.snapshots = Snapshots(cfg.storage.snapshots_dir)
        self._lock = threading.Lock()
        self._pictures: OrderedDict[tuple[datetime, bool, int], bytes] = OrderedDict()
        self._bytes = 0

    def frame(self, at: datetime) -> Frame | None:
        return self.snapshots.frame(at, self.cfg)

    def jpeg(self, at: datetime, marked: bool, width: int) -> bytes | None:
        key = (at, marked, width)
        with self._lock:
            if key in self._pictures:
                self._pictures.move_to_end(key)
                return self._pictures[key]
        frame = self.frame(at)
        if frame is None:
            return None
        with RENDERS:
            photo = camera_photo(frame, self.cfg, marked, width)
        if photo is None:
            return None
        with self._lock:
            if key not in self._pictures:
                self._pictures[key] = photo.image
                self._bytes += len(photo.image)
            while self._bytes > KEPT_BYTES and len(self._pictures) > 1:
                self._bytes -= len(self._pictures.popitem(last=False)[1])
        return photo.image


class WebPage:
    def __init__(self, notifier: Notifier, host: str | None, port: int):
        self.notifier = notifier
        self.cfg = notifier.cfg
        self.host = host or ""
        self.port = port
        self.frames = FrameCache(notifier.cfg)
        self.saved = SavedFrames(notifier.cfg)
        self._made: dict[tuple[str, str], tuple[float, int, dict]] = {}
        self._made_lock = threading.Lock()
        self._making = threading.Lock()  # one timeline or panel made at a time, not one per browser
        # Saved frames are kept by the browser; a program started again may draw them otherwise.
        self.version = int(time.time())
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
            "lang": get_language(),
            "text": {key: t(key) for key in PAGE_TEXTS},
            "sides": {side.value: side_label(side) for side in Side},
            "quick": [{"label": label, "data": data} for label, data in self.notifier.naps.quick_buttons()],
            "mute": {"label": t("web.mute", hours=hours), "data": f"climate:mute:{hours}"},
            "unmute": t("climate.btn_unmute"),
            "every": self.cfg.storage.snapshot_every_seconds,  # 0: frames are not saved
            # Readings further apart than this are a break in the line, as the tiles call them old.
            "reading_gap": STALE_POLLS * self.cfg.thermometers.every_minutes * 60,
            # Where a report day begins, in seconds after midnight: the page picks days by it.
            "day_start": _seconds_of(parse_day_start(self.cfg.tracking.day_starts_at)),
            "version": self.version,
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
            "at": None if frame is None else wall(frame.time),
            "clock": wall(self.notifier.clock()),
            "caption": "" if frame is None else photo_caption(frame),
            "now": {
                "side": None if now.side is None else now.side.value,
                "head": now.head,
                "stint": now.stint,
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
        return {"entries": [{**entry, "started": wall(entry["started"])} for entry in self.notifier.naps.entries()]}

    def timeline(self, day: str) -> dict:
        """What the timeline shows for the last 24 hours ("recent") or a calendar day."""
        wanted = self.day_asked(day)
        return self._kept(("timeline", day), TIMELINE_SECONDS, lambda: self._timeline(wanted))

    def days(self, day: str) -> dict:
        """Left and right per day up to the range shown, as the chart's lower panel."""
        wanted = self.day_asked(day)
        return self._kept(("days", day), DAYS_SECONDS, lambda: self._days(wanted))

    def day_asked(self, day: str) -> date | None:
        """None for the last 24 hours, else a report day that has begun. ValueError for anything
        else: not a day, one that does not exist such as 2026-02-30, or one out of reach."""
        if day == "recent":
            return None
        if not DAY.fullmatch(day):
            raise ValueError(day)
        wanted = date.fromisoformat(day)
        begins = datetime.combine(wanted, parse_day_start(self.cfg.tracking.day_starts_at))
        if wanted < FIRST_DAY or begins > self.notifier.clock():
            raise ValueError(day)
        return wanted

    def _kept(self, key: tuple[str, str], seconds: float, make) -> dict:
        """Made again after the given seconds, or at once when sleep was logged in the meantime."""
        def fresh(made):
            return made is not None and made[1] == self.notifier.changes and time.monotonic() - made[0] < seconds

        with self._made_lock:
            made = self._made.get(key)
        if fresh(made):
            return made[2]
        with self._making:
            with self._made_lock:
                made = self._made.get(key)
            if fresh(made):  # made meanwhile for another browser
                return made[2]
            # Counted before: sleep logged while this is made makes it again next time.
            changes = self.notifier.changes
            result = make()
            now = time.monotonic()
            with self._made_lock:
                self._made = {k: v for k, v in self._made.items() if now - v[0] < KEPT_SECONDS}
                self._made[key] = (now, changes, result)
        return result

    def _timeline(self, day: date | None) -> dict:
        """The head and the sleep as /chart draws them, the sleep as /sleep and the report word it,
        the movement sleep is told from, the thermometers, and when frames were saved."""
        data = self.notifier.chart_data(day, with_days=False)
        since, until, summary = data.since, data.until, data.summary
        total, periods = self.notifier.sleep_lines(data.periods, data.activity, since, data.now, day)
        start = since.replace(second=0, microsecond=0)
        minutes = minute_motion([row for row in data.activity if since <= row[0] < until], self.cfg.sleep)
        count = max(0, -(-int((until - start).total_seconds()) // 60))
        letters, moving = [" "] * count, [-1] * count
        for minute, motion in minutes.items():
            i = int((minute - start).total_seconds() // 60)
            if 0 <= i < count:
                letters[i] = MINUTE_LETTERS[motion.kind]
                moving[i] = -1 if motion.moving is None else round(100 * motion.moving)
        return {
            "title": data.title,
            "since": wall(since),
            "until": wall(until),
            "now": wall(data.now),
            "empty": None if summary is not None else data.empty,
            "tabs": [{"label": label, "day": value.removeprefix("chart:")} for row in data.buttons for label, value in row],
            "head": [] if summary is None else [
                [wall(s.start), wall(s.end), s.side.value, _segment_text(s)] for s in summary.segments
            ],
            "legend": [] if summary is None else [
                {"side": side.value, "text": text, "seconds": round(summary.totals[side])} for side, text in legend(summary)
            ],
            "bar": [] if summary is None else [{"side": side.value, "share": share} for side, share in bar(summary)],
            "sleep": {
                "total": total,
                # A start cut at the range's beginning, or an end at its close or now, is no change.
                "list": [
                    {"start": wall(p.start), "end": wall(p.end), "manual": p.manual, "text": line,
                     "cut_start": p.continued, "cut_end": p.goes_on or p.ongoing}
                    for p, line in periods
                ],
                "bars": [[wall(p.start), wall(p.end), p.manual] for p in data.sleep],
                "both": [[wall(a), wall(b)] for a, b in shared(data.sleep)],
            },
            "minutes": {"start": wall(start), "kinds": "".join(letters), "moving": moving},
            "climate": self._climate_series(since, until),
            "frames": _steps(self.saved.snapshots.times(since, until)),
        }

    def _days(self, day: date | None) -> dict:
        day_start = parse_day_start(self.cfg.tracking.day_starts_at)
        return {"days": [
            {
                "day": summary.day.isoformat(),
                "label": day_label(summary.day, day_start),
                "left": round(summary.totals[Side.LEFT]),
                "right": round(summary.totals[Side.RIGHT]),
                "left_text": fmt_duration(summary.totals[Side.LEFT]),
                "right_text": fmt_duration(summary.totals[Side.RIGHT]),
            }
            for summary in self.notifier.chart_days(day)[-DAYS_SHOWN:]
        ]}

    def _climate_series(self, since: datetime, until: datetime) -> list[dict]:
        """Each thermometer's readings over the period, with the limits its tile is coloured by."""
        thermometers = self.cfg.thermometers
        devices = thermometers.devices
        if not devices:
            return []
        storage = Storage(self.cfg.storage.db_path)
        try:
            readings = storage.climate(since, until)
        finally:
            storage.close()
        points: dict[str, list] = defaultdict(list)
        for address, reading in readings:
            points[address].append([wall(reading.time), round(reading.temperature, 1), reading.humidity])
        series = []
        for device in devices:
            limits = device.limits_from(thermometers.limits)
            series.append({
                "name": label(device, len(devices)),
                "cold": limits.cold_below,
                "points": points.get(device.address, []),
            })
        return series

    def snapshot(self, at: datetime) -> dict | None:
        """What the page says under a saved frame: the caption /photo gives it, and how long ago
        it was."""
        frame = self.saved.frame(at)
        if frame is None:
            return None
        ago = (self.notifier.clock() - frame.time).total_seconds()
        return {
            "at": wall(frame.time),
            "caption": photo_caption(frame),
            "ago": t("web.ago", ago=fmt_duration(ago)) if 0 <= ago < 86400 else None,
        }

    def command(self, text: str) -> dict:
        if command_name(text).removeprefix("/") not in self.commands:
            return {}
        return answer(self.notifier.handle_command(text))

    def press(self, data: str) -> dict:
        if len(data.encode()) > MAX_DATA:
            return {}
        return answer(self.notifier.press(data))


def _seconds_of(moment) -> int:
    return moment.hour * 3600 + moment.minute * 60 + moment.second


def _segment_text(segment: Segment) -> str:
    """A stretch of the head on one side, as the timeline names it under the finger."""
    return t("web.segment", side=side_label(segment.side), start=f"{segment.start:%H:%M}",
             end=f"{segment.end:%H:%M}", duration=fmt_duration(segment.seconds))


def _steps(times: list[datetime]) -> dict:
    """When frames were saved: the first, then the seconds to each next one, much shorter than
    every time in full and sent again every minute."""
    seconds = [wall(moment) for moment in times]
    return {"first": seconds[0] if seconds else None, "steps": [b - a for a, b in zip(seconds, seconds[1:])]}


def _seconds(query: dict[str, list[str]]) -> datetime | None:
    """The moment in ?at=, as wall() gives it to the page; None if it is not one."""
    value = query.get("at", [""])[0]
    return moment(int(value)) if SECONDS.fullmatch(value) else None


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
        query = parse_qs(url.query)
        page = self.server.page
        if url.path == "/":
            self._send(HTTPStatus.OK, page.html(), "text/html; charset=utf-8")
        elif url.path in FILES:
            name, content_type = FILES[url.path]
            self._send(HTTPStatus.OK, PAGE.with_name(name).read_bytes(), content_type, "no-cache")
        elif url.path == "/api/state":
            self._json(page.state())
        elif url.path == "/api/naps":
            self._json(page.naps())
        elif url.path in ("/api/timeline", "/api/days"):
            day = query.get("day", ["recent"])[0]
            try:
                page.day_asked(day)
            except ValueError:
                self._send(HTTPStatus.BAD_REQUEST, b"", "text/plain")
            else:
                self._json(page.timeline(day) if url.path == "/api/timeline" else page.days(day))
        elif url.path == "/api/snapshot":
            at = _seconds(query)
            info = None if at is None else page.snapshot(at)
            if info is None:
                self._send(HTTPStatus.NOT_FOUND if at is not None else HTTPStatus.BAD_REQUEST, b"", "text/plain")
            else:
                self._json(info)
        elif url.path == "/snapshot.jpg":
            at = _seconds(query)
            marked = query.get("marked", ["1"])[0] != "0"
            width = WIDTHS.get(query.get("size", ["full"])[0], WIDTHS["full"])
            jpeg = None if at is None else page.saved.jpeg(at, marked, width)
            if jpeg is None:
                self._send(HTTPStatus.NOT_FOUND if at is not None else HTTPStatus.BAD_REQUEST, b"", "text/plain")
            else:
                # A saved frame does not change: the browser keeps it while the timeline is scrubbed.
                self._send(HTTPStatus.OK, jpeg, "image/jpeg", "private, max-age=86400")
        elif url.path == "/frame.jpg":
            frame = page.notifier.frame
            marked = query.get("marked", ["1"])[0] != "0"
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
        body = json.dumps(data, ensure_ascii=False, separators=(",", ":")).encode()
        packed = len(body) >= GZIP_FROM and "gzip" in self.headers.get("Accept-Encoding", "")
        self._send(status, gzip.compress(body, 5) if packed else body, "application/json; charset=utf-8",
                   encoding="gzip" if packed else None)

    def _send(self, status: HTTPStatus, body: bytes, content_type: str, cache: str = "no-store",
              encoding: str | None = None) -> None:
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", cache)
        if encoding:
            self.send_header("Content-Encoding", encoding)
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
