"""Saved frames: every storage.snapshot_every_seconds the run saves the clean frame and a line in
analysis.jsonl with everything that was detected in it. `noggin-compass draw` and the web page's
timeline make the picture of a saved frame from the two, through preview.picture, the function
that drew it live."""

from __future__ import annotations

import bisect
import json
import os
import re
import threading
from collections import OrderedDict
from dataclasses import dataclass, field
from datetime import date, datetime, time, timedelta
from pathlib import Path

import cv2
import numpy as np

from .config import Config, DetectorConfig
from .head import HeadEstimate, Side, estimate_head
from .pose import Person
from .preview import Frame

ANALYSIS = "analysis.jsonl"
# Days whose frames stay listed: today, yesterday and a few looked at. The others are listed again
# when asked for, so a program that runs for months does not keep every day it was asked about.
KEPT_DAYS = 8
# HHMMSS_<side>_<score>.jpg, as save_snapshot names a frame. A copy that `draw` makes next to it
# ends in _drawn.jpg and is not a saved frame.
NAME = re.compile(r"(\d{2})(\d{2})(\d{2})_[a-z]+_(?:[+-]\d+\.\d\d|na)\.jpg")


def save_snapshot(
    shot: Frame,
    root: str,
    detector: DetectorConfig,
    motion: float | None = None,
    presence: float | None = None,
) -> None:
    """Save the clean frame (to review it or fine-tune the model later) and a line in
    analysis.jsonl with everything that was detected and the corner notes. The jsonl is enough to
    recompute stats and tune settings without running the model again, and `draw` and the web page
    make the same picture as the preview from it when someone wants to look, so a drawn copy is
    not kept."""
    ts, estimate, person = shot.time, shot.estimate, shot.person
    folder = Path(root) / f"{ts:%Y-%m-%d}"
    folder.mkdir(parents=True, exist_ok=True)
    score = f"{estimate.score:+.2f}" if estimate.score is not None else "na"
    name = f"{ts:%H%M%S}_{estimate.side.value}_{score}"
    cv2.imwrite(str(folder / f"{name}.jpg"), shot.image)
    record = {
        "time": ts.isoformat(timespec="seconds"),
        "file": f"{name}.jpg",
        "side": estimate.side.value,
        "score": None if estimate.score is None else round(estimate.score, 3),
        "method": estimate.code,
        # Direction from the shoulders to the top of the head, for drawing the snapshot later.
        "axis": None if estimate.axis is None else [round(float(v), 3) for v in estimate.axis],
        "motion": None if motion is None else round(motion, 4),
        # How sure the presence check was that the baby is in the crib, to tune presence.threshold.
        "presence": None if presence is None else round(presence, 3),
        "model": detector.model,
        "imgsz": detector.imgsz,
        "upright": detector.upright,
        # Coordinates are in pixels of the saved frame, which is already cropped to camera.roi.
        "box": None if person is None else [round(float(v), 1) for v in person.box],
        "keypoints": None if person is None else [
            [round(float(x), 1), round(float(y), 1), round(float(c), 3)]
            for (x, y), c in zip(person.xy, person.conf)
        ],
        # The lines in the picture's corner then: asleep or not, the thermometers.
        "notes": shot.notes,
    }
    with open(folder / ANALYSIS, "a", encoding="utf-8") as out:
        out.write(json.dumps(record, ensure_ascii=False) + "\n")


def read_record(path: Path) -> dict | None:
    """The line of analysis.jsonl about a saved frame: the last one, as a restart within the same
    second writes the file again."""
    analysis = path.parent / ANALYSIS
    if not analysis.exists():
        return None
    record = None
    with open(analysis, encoding="utf-8") as lines:
        for line in lines:
            found = _parse(line)
            if found is not None and found.get("file") == path.name:
                record = found
    return record


def _parse(line: str | bytes) -> dict | None:
    try:
        found = json.loads(line)
    except (json.JSONDecodeError, UnicodeDecodeError):  # a line cut short when the program was stopped
        return None
    return found if isinstance(found, dict) else None


def frame_of(image: np.ndarray, record: dict, cfg: Config) -> Frame:
    """A saved frame and what was made of it, as the live run had them."""
    method, _, axis_source = record["method"].partition("/")
    estimate = HeadEstimate(Side(record["side"]), record["score"], method, axis_source)
    shot = Frame(image, None, estimate, datetime.fromisoformat(record["time"]), record.get("notes") or [])
    if not record["keypoints"]:
        return shot
    points = np.array(record["keypoints"], dtype=float)
    shot.person = Person(np.array(record["box"], dtype=float), 0.0, points[:, :2], points[:, 2])
    if record.get("axis"):
        estimate.axis = tuple(record["axis"])
        return shot
    # Snapshots saved before the axis was stored: recompute it. Without the first pass axis, on a
    # frame without shoulders the arrow follows head.fallback_head_direction.
    estimate.axis = estimate_head(
        shot.person.xy, shot.person.conf, cfg.head, min_conf=cfg.detector.min_keypoint_conf
    ).axis
    return shot


@dataclass
class _Day:
    folder: Path
    listed: int | None = None  # the folder's mtime when it was listed
    times: list[datetime] = field(default_factory=list)  # sorted
    names: list[str] = field(default_factory=list)  # the file saved at each time
    lines: dict[str, tuple[int, int]] = field(default_factory=dict)  # file: (offset, length) in analysis.jsonl
    read: int = 0  # bytes of analysis.jsonl looked through


class Snapshots:
    """The saved frames by time, for the web page's timeline. A day's folder is listed once and
    again only when it changes, as today's does with every new frame. Of its analysis.jsonl only
    the lines added since the last look are read, and a line itself only when its frame is shown."""

    def __init__(self, root: str | Path):
        self.root = Path(root)
        self._lock = threading.Lock()
        self._days: OrderedDict[date, _Day] = OrderedDict()

    def times(self, since: datetime, until: datetime) -> list[datetime]:
        """When the frames in [since, until) were saved."""
        found: list[datetime] = []
        with self._lock:
            day = since.date()
            while datetime.combine(day, time()) < until:
                known = self._day(day)
                if known is not None:
                    found += known.times[bisect.bisect_left(known.times, since):bisect.bisect_left(known.times, until)]
                day += timedelta(days=1)
        return found

    def nearest(self, at: datetime, within: timedelta) -> datetime | None:
        """The time of the frame saved closest to `at`, if one is within `within` of it."""
        near = self.times(at - within, at + within + timedelta(seconds=1))
        return min(near, key=lambda saved: abs(saved - at), default=None)

    def frame(self, at: datetime, cfg: Config) -> Frame | None:
        """The frame saved at `at`, to the second, and what was made of it. None if no frame was
        saved then, or it cannot be read."""
        at = at.replace(microsecond=0)
        with self._lock:
            known = self._day(at.date())
            if known is None:
                return None
            i = bisect.bisect_left(known.times, at)
            if i == len(known.times) or known.times[i] != at:
                return None
            name = known.names[i]
            if name not in known.lines:
                self._read_lines(known)
            place = known.lines.get(name)
            folder = known.folder
        if place is None:
            return None
        try:
            with open(folder / ANALYSIS, "rb") as analysis:
                analysis.seek(place[0])
                record = _parse(analysis.read(place[1]))
        except OSError:
            return None
        image = cv2.imread(str(folder / name))
        if record is None or image is None:
            return None
        try:
            return frame_of(image, record, cfg)
        except (KeyError, TypeError, ValueError):  # a line from an older version of the program
            return None

    def _day(self, day: date) -> _Day | None:
        folder = self.root / f"{day:%Y-%m-%d}"
        try:
            changed = folder.stat().st_mtime_ns
        except OSError:
            self._days.pop(day, None)
            return None
        known = self._days.setdefault(day, _Day(folder))
        self._days.move_to_end(day)
        while len(self._days) > KEPT_DAYS:  # the days looked at longest ago are listed again if asked for
            self._days.popitem(last=False)
        if known.listed != changed:
            saved: dict[datetime, str] = {}
            try:
                with os.scandir(folder) as entries:
                    for entry in entries:
                        match = NAME.fullmatch(entry.name)
                        if match is None:
                            continue
                        hour, minute, second = (int(part) for part in match.groups())
                        if hour < 24 and minute < 60 and second < 60:
                            saved[datetime.combine(day, time(hour, minute, second))] = entry.name
            except OSError:
                return None
            known.times = sorted(saved)
            known.names = [saved[moment] for moment in known.times]
            known.listed = changed
        return known

    @staticmethod
    def _read_lines(known: _Day) -> None:
        """Index the lines added to analysis.jsonl since the last look. A line still being written
        is left for the next one."""
        path = known.folder / ANALYSIS
        try:
            with open(path, "rb") as analysis:
                if os.fstat(analysis.fileno()).st_size < known.read:  # written anew
                    known.read, known.lines = 0, {}
                analysis.seek(known.read)
                chunk = analysis.read()
        except OSError:
            return
        whole = chunk[:chunk.rfind(b"\n") + 1]
        offset = known.read
        for line in whole.splitlines(keepends=True):
            record = _parse(line)
            if record is not None and isinstance(record.get("file"), str):
                known.lines[record["file"]] = (offset, len(line))  # the last line of a file wins
            offset += len(line)
        known.read += len(whole)
