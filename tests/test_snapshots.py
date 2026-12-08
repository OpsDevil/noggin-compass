import os
from datetime import datetime, timedelta

import numpy as np

from noggin_compass.config import Config, DetectorConfig
from noggin_compass.head import HeadEstimate, Side
from noggin_compass.preview import Frame
from noggin_compass.snapshots import KEPT_DAYS, Snapshots, save_snapshot

T0 = datetime(2026, 11, 6, 23, 59, 40)


def save(root, at, side=Side.LEFT, notes=()):
    image = np.full((40, 60, 3), at.second, np.uint8)
    estimate = HeadEstimate(side, 0.8 if side == Side.LEFT else None, method="both_ears" if side == Side.LEFT else "no_person")
    save_snapshot(Frame(image, None, estimate, at, list(notes)), str(root), DetectorConfig())


def touch(folder):
    """A new mtime for the folder, as a new file gives it; set by hand so a coarse clock cannot hide it."""
    stat = folder.stat()
    os.utime(folder, ns=(stat.st_atime_ns, stat.st_mtime_ns + 1_000_000_000))


def test_frames_are_found_by_time_across_midnight(tmp_path):
    for seconds in (0, 10, 20, 30):
        save(tmp_path, T0 + timedelta(seconds=seconds))
    # Not saved frames: a copy drawn by `draw`, and other files.
    (tmp_path / "2026-11-06" / "235940_left_+0.80_drawn.jpg").write_bytes(b"")
    (tmp_path / "2026-11-06" / "notes.txt").write_text("")
    snapshots = Snapshots(tmp_path)
    found = snapshots.times(T0, T0 + timedelta(minutes=1))
    assert found == [T0, T0 + timedelta(seconds=10), datetime(2026, 11, 7, 0, 0), datetime(2026, 11, 7, 0, 0, 10)]
    assert snapshots.times(T0 + timedelta(seconds=1), T0 + timedelta(seconds=20)) == [T0 + timedelta(seconds=10)]
    assert snapshots.times(datetime(2026, 11, 1), datetime(2026, 11, 2)) == []


def test_a_new_frame_is_seen_and_its_line_read(tmp_path):
    save(tmp_path, T0, notes=["first"])
    snapshots = Snapshots(tmp_path)
    assert snapshots.frame(T0, Config()).notes == ["first"]
    later = T0 + timedelta(seconds=10)
    save(tmp_path, later, Side.ABSENT, notes=["second"])
    touch(tmp_path / "2026-11-06")
    assert snapshots.times(T0, T0 + timedelta(seconds=11)) == [T0, later]
    frame = snapshots.frame(later, Config())
    assert frame.notes == ["second"] and frame.estimate.side == Side.ABSENT and frame.time == later
    assert int(frame.image[0, 0, 0]) == later.second


def test_the_last_line_of_a_frame_wins_and_a_line_being_written_waits(tmp_path):
    save(tmp_path, T0, notes=["first"])
    save(tmp_path, T0, notes=["again"])  # a restart within the same second
    analysis = tmp_path / "2026-11-06" / "analysis.jsonl"
    with open(analysis, "a", encoding="utf-8") as out:
        out.write('{"time": "2026-11-06T23:59:50", "file": "235950_left_+0.80.jpg", "si')
    snapshots = Snapshots(tmp_path)
    assert snapshots.frame(T0, Config()).notes == ["again"]
    later = T0 + timedelta(seconds=10)
    save(tmp_path, later)  # its image is there, its line follows the broken one
    touch(tmp_path / "2026-11-06")
    assert snapshots.frame(later, Config()) is None  # the line it was appended to is broken


def test_a_frame_without_its_line_or_image_is_not_shown(tmp_path):
    save(tmp_path, T0)
    folder = tmp_path / "2026-11-06"
    (folder / "235950_left_+0.80.jpg").write_bytes(b"not a jpeg")
    touch(folder)
    snapshots = Snapshots(tmp_path)
    assert snapshots.frame(T0 + timedelta(seconds=10), Config()) is None  # no line for it
    assert snapshots.frame(T0 + timedelta(seconds=5), Config()) is None  # no frame then
    (folder / "235940_left_+0.80.jpg").unlink()
    touch(folder)
    assert snapshots.frame(T0, Config()) is None


def test_nearest_frame_within_reach(tmp_path):
    save(tmp_path, T0)
    save(tmp_path, T0 + timedelta(seconds=10))
    snapshots = Snapshots(tmp_path)
    reach = timedelta(seconds=30)
    assert snapshots.nearest(T0 + timedelta(seconds=4), reach) == T0
    assert snapshots.nearest(T0 + timedelta(seconds=6), reach) == T0 + timedelta(seconds=10)
    assert snapshots.nearest(T0 + timedelta(seconds=41), reach) is None
    assert Snapshots(tmp_path / "nothing").nearest(T0, reach) is None


def test_only_a_few_days_stay_listed(tmp_path):
    days = [T0 + timedelta(days=n) for n in range(KEPT_DAYS + 4)]
    for at in days:
        save(tmp_path, at)
    snapshots = Snapshots(tmp_path)
    for at in days:
        assert snapshots.times(at, at + timedelta(seconds=1)) == [at]
    assert len(snapshots._days) == KEPT_DAYS
    # A day let go is listed again when it is asked for.
    assert snapshots.times(days[0], days[0] + timedelta(seconds=1)) == [days[0]]
