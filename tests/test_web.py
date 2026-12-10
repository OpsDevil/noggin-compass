import gzip
import json
import logging
import re
import urllib.error
import urllib.request
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import pytest

from noggin_compass import keychain, notify, telegram, web
from noggin_compass.chart import legend
from noggin_compass.climate import ClimateWatch
from noggin_compass.config import Config, Thermometer, load_config
from noggin_compass.head import HeadEstimate, Side
from noggin_compass.i18n import set_language
from noggin_compass.preview import Frame
from noggin_compass.snapshots import save_snapshot
from noggin_compass.storage import Storage
from noggin_compass.telegram import Photo, Reply
from noggin_compass.thermometer import Reading
from noggin_compass.tracker import Segment

T0 = datetime(2026, 11, 4, 22, 0)
CRIB = "5E1A7C30-9B2D-4F86-A1C4-3D7E9F2B6A18"
ROOM = "C9047B2E-61D3-4A5F-8E2B-07F4D1A93C5D"


@pytest.fixture
def cfg(tmp_path, monkeypatch):
    monkeypatch.delenv(telegram.TOKEN_ENV, raising=False)
    monkeypatch.setattr(keychain, "read", lambda service: None)
    cfg = Config()
    cfg.storage.db_path = str(tmp_path / "db.sqlite")
    cfg.storage.snapshots_dir = str(tmp_path / "snapshots")
    return cfg


@pytest.fixture
def page(cfg):
    page = web.WebPage(notify.Notifier(cfg, live=False), "127.0.0.1", 0)
    page.start()
    yield page
    page.stop()


def url(page, path):
    return f"http://127.0.0.1:{page.port}{path}"


def get(page, path):
    with urllib.request.urlopen(url(page, path), timeout=5) as response:
        return response.read()


def post(page, path, body, content_type="application/json"):
    request = urllib.request.Request(url(page, path), data=json.dumps(body).encode(),
                                     headers={"Content-Type": content_type})
    with urllib.request.urlopen(request, timeout=5) as response:
        return json.load(response)


def setup_of(html: str) -> dict:
    start = html.index('type="application/json">') + len('type="application/json">')
    return json.loads(html[start:html.index("</script>", start)])


def frame(at=T0):
    image = np.full((300, 400, 3), 120, dtype=np.uint8)
    return Frame(image, None, HeadEstimate(Side.LEFT, 0.62), at, ["Asleep for 40 min, since 21:20."])


def test_page_has_the_bots_nap_buttons_and_its_words(cfg):
    page = web.WebPage(notify.Notifier(cfg, live=False), "127.0.0.1", 0)
    setup = setup_of(page.html().decode())
    assert setup["quick"][:2] == [{"label": "15 min", "data": "nap:add:15"}, {"label": "30 min", "data": "nap:add:30"}]
    assert setup["mute"] == {"label": "Mute the cold alarm for 2 h", "data": "climate:mute:2"}
    assert setup["text"]["nap.btn.sleep"] == "Fell asleep now"
    assert all(setup["text"][key] != key for key in web.PAGE_TEXTS)
    assert setup["every"] == cfg.storage.snapshot_every_seconds
    assert setup["reading_gap"] == 2 * cfg.thermometers.every_minutes * 60 and setup["day_start"] == 0


def test_page_script_asks_only_for_words_it_is_given():
    script = (Path(web.__file__).parent / "web.js").read_text(encoding="utf-8")
    asked = set(re.findall(r'"((?:web|chart|nap|climate|bot)\.[\w.]+)"', script))
    assert asked and asked <= set(web.PAGE_TEXTS), asked - set(web.PAGE_TEXTS)


def test_page_speaks_the_language_of_the_program(cfg):
    set_language("ru")
    html = web.WebPage(notify.Notifier(cfg, live=False), "127.0.0.1", 0).html().decode()
    assert '<html lang="ru">' in html
    assert setup_of(html)["text"]["web.naps"] == "Сон вне кроватки"


def test_before_the_first_frame(page):
    state = json.loads(get(page, "/api/state"))
    assert state["frame"] is None and state["climate"] is None
    assert state["now"]["head"] == "No data yet: the program has just started."
    assert state["now"]["side"] is None
    with pytest.raises(urllib.error.HTTPError) as error:
        get(page, "/frame.jpg")
    assert error.value.code == 404


def test_picture_is_the_one_marked_and_photo_send(page, cfg):
    shot = frame()
    page.notifier.set_frame(shot)
    state = json.loads(get(page, "/api/state"))
    assert state["caption"] == "22:00:00, head turned left (score +0.62)"
    assert state["frame"] == "2026-11-04T22:00:00"
    marked, plain = get(page, "/frame.jpg?marked=1"), get(page, "/frame.jpg?marked=0")
    assert marked == notify.camera_photo(shot, cfg, marked=True).image
    assert plain == notify.camera_photo(shot, cfg, marked=False).image
    assert marked != plain


def test_now_card_says_what_now_says(page, cfg):
    cfg.alerts.max_same_side_minutes = 180
    notifier = page.notifier
    current = Segment(Side.RIGHT, T0, T0 + timedelta(hours=3, minutes=5))
    notifier.update(current.end, current, notify.monitor_from_config(cfg), "Not asleep right now.")
    notifier.clock = lambda: current.end
    now = json.loads(get(page, "/api/state"))["now"]
    assert now["side"] == "right" and now["due"] is True
    parts = [now[key] for key in ("silent", "head", "balance", "turn", "asleep") if now[key]]
    assert "\n".join(parts) == notifier.now_text()
    assert now["right"] == pytest.approx(3 * 3600 + 300)


def test_naps_are_logged_changed_and_deleted_as_in_the_bot(page):
    assert json.loads(get(page, "/api/naps")) == {"entries": []}
    added = post(page, "/api/press", {"data": "nap:add:30"})
    assert added["text"].startswith("Logged sleep outside the crib:") and "30 min" in added["text"]
    entry = json.loads(get(page, "/api/naps"))["entries"][0]
    assert not entry["open"] and "30 min" in entry["text"]

    changed = post(page, "/api/press", {"data": f"nap:span:{entry['id']}:1000:1145"})
    assert "10:00-11:45" in changed["text"] and "1 h 45 min" in changed["text"]
    assert post(page, "/api/press", {"data": f"nap:span:{entry['id']}:1000:1000"})["text"] == (
        "Check the times: the sleep must last at least a minute."
    )
    by_clock = post(page, "/api/command", {"text": "/nap 14:10-15:30"})
    assert "14:10-15:30" in by_clock["text"]

    post(page, "/api/press", {"data": f"nap:del:{entry['id']}"})
    assert ["14:10" in e["text"] for e in json.loads(get(page, "/api/naps"))["entries"]] == [True]


def test_open_nap_shows_until_woken(page):
    post(page, "/api/press", {"data": "nap:sleep"})
    entry = json.loads(get(page, "/api/naps"))["entries"][0]
    assert entry["open"] and entry["text"].startswith("Asleep outside the crib since")


def test_timeline_is_what_the_chart_and_sleep_show(page, cfg):
    cfg.thermometers.devices = [Thermometer(CRIB, "Crib", {"cold_below": 20})]
    # Midday, so the hour below is all today's; half past a minute, so its first and last minutes
    # have enough frames.
    now = datetime.now().replace(hour=12, minute=0, second=30, microsecond=0)
    page.notifier.clock = lambda: now
    storage = Storage(cfg.storage.db_path)
    for i in range(0, 3600):  # an hour on the right, lying still: asleep
        storage.add(now - timedelta(seconds=3600 - i), HeadEstimate(Side.RIGHT, -0.8), motion=0.0)
    storage.add_climate(CRIB, Reading(now - timedelta(minutes=30), 19.46, 50, 2.9))
    storage.add_climate(ROOM, Reading(now - timedelta(minutes=30), 25.0, 30, 2.9))  # not a thermometer in use
    storage.close()
    timeline = json.loads(get(page, "/api/timeline?day=recent"))
    data = page.notifier.chart_data()
    assert timeline["title"] == data.title and timeline["empty"] is None
    assert timeline["until"] - timeline["since"] == 24 * 3600 and timeline["now"] == web.wall(now)
    assert [tab["day"] for tab in timeline["tabs"]][:2] == ["recent", f"{now:%Y-%m-%d}"]
    assert timeline["head"] == [[web.wall(s.start), web.wall(s.end), "right", f"right {s.start:%H:%M}-{s.end:%H:%M}, 1 h 00 min"]
                                for s in data.summary.segments]
    assert [(item["side"], item["text"], item["seconds"]) for item in timeline["legend"]] == [
        (side.value, text, round(data.summary.totals[side])) for side, text in legend(data.summary)
    ]
    assert timeline["bar"] == [{"side": "left", "share": 0.0}, {"side": "center", "share": 0.0},
                               {"side": "right", "share": 1.0}]
    sleep = timeline["sleep"]
    assert "\n".join([sleep["total"]] + [item["text"] for item in sleep["list"]]) == page.notifier.sleep_text()
    assert sleep["bars"] == [[web.wall(p.start), web.wall(p.end), False] for p in data.sleep]
    minutes = timeline["minutes"]
    assert len(minutes["kinds"]) == len(minutes["moving"]) == 24 * 60 + 1
    assert minutes["kinds"].strip(" ") == "s" * len(minutes["kinds"].strip(" ")) and max(minutes["moving"]) == 0
    assert timeline["climate"] == [{"name": "Crib", "cold": 20, "points": [[web.wall(now - timedelta(minutes=30)), 19.5, 50]]}]
    assert timeline["frames"] == {"first": None, "steps": []} and "days" not in timeline
    days = json.loads(get(page, "/api/days?day=recent"))["days"]
    assert days[-1]["right"] == round(data.days[-1].totals[Side.RIGHT]) and days[-1]["right_text"] == "1 h 00 min"
    tomorrow = now.date() + timedelta(days=1)
    for path in ("/api/timeline", "/api/days"):
        for bad in ("../../etc", "2026-02-30", "9999-12-31", "0001-01-01", "1969-12-31", f"{tomorrow}"):
            with pytest.raises(urllib.error.HTTPError) as error:
                get(page, f"{path}?day={bad}")
            assert error.value.code == 400, (path, bad)
        assert json.loads(get(page, f"{path}?day={now:%Y-%m-%d}"))


def test_day_panel_is_the_charts_lower_panel(cfg):
    notifier = notify.Notifier(cfg, live=False)
    now = datetime.now().replace(second=30, microsecond=0)
    notifier.clock = lambda: now
    storage = Storage(cfg.storage.db_path)
    for i in range(0, 3 * 3600, 5):  # three hours on the left two days ago, an hour on the right yesterday
        storage.add(now - timedelta(days=2, seconds=i), HeadEstimate(Side.LEFT, 0.8), motion=0.0)
    for i in range(0, 3600, 5):
        storage.add(now - timedelta(days=1, seconds=i), HeadEstimate(Side.RIGHT, -0.8), motion=0.0)
    storage.close()
    for day in (None, (now - timedelta(days=1)).date()):
        chart = [(summary.day, dict(summary.totals)) for summary in notifier.chart_data(day).days]
        assert [(summary.day, dict(summary.totals)) for summary in notifier.chart_days(day)] == chart
        assert any(totals.get(Side.LEFT) for _, totals in chart) and any(totals.get(Side.RIGHT) for _, totals in chart)


def test_big_answers_are_compressed_for_browsers_that_take_it(page):
    request = urllib.request.Request(url(page, "/api/timeline?day=recent"), headers={"Accept-Encoding": "gzip, br"})
    with urllib.request.urlopen(request, timeout=5) as response:
        assert response.headers["Content-Encoding"] == "gzip"
        packed = json.loads(gzip.decompress(response.read()))
    with urllib.request.urlopen(url(page, "/api/timeline?day=recent"), timeout=5) as response:
        assert response.headers["Content-Encoding"] is None
        assert json.load(response) == packed


def test_timeline_of_a_day_words_its_sleep_as_the_report(page, cfg):
    day = (datetime.now() - timedelta(days=2)).date()
    storage = Storage(cfg.storage.db_path)
    start = datetime.combine(day, datetime.min.time()) + timedelta(hours=23)
    for i in range(0, 2 * 3600, 2):  # asleep from 23:00 across midnight
        storage.add(start + timedelta(seconds=i), HeadEstimate(Side.LEFT, 0.8), motion=0.0)
    storage.close()
    timeline = json.loads(get(page, f"/api/timeline?day={day}"))
    assert timeline["title"] == f"Head on {day:%d.%m}"
    assert timeline["sleep"]["total"].startswith("1 h 00 min, sleeps: 1")
    asleep = timeline["sleep"]["list"][0]
    assert asleep["text"].endswith("(goes on into the next day)")
    # Midnight cuts the sleep: its start is a falling asleep, its end is no waking up.
    assert (asleep["cut_start"], asleep["cut_end"]) == (False, True)
    # The next day goes on from midnight, and the frames end with the baby asleep: neither end of
    # that piece is a change either.
    following = json.loads(get(page, f"/api/timeline?day={day + timedelta(days=1)}"))["sleep"]["list"][0]
    assert (following["cut_start"], following["cut_end"]) == (True, True)


def test_saved_frames_are_drawn_as_the_live_one(page, cfg, tmp_path):
    cfg.storage.snapshots_dir = str(tmp_path / "snapshots")
    page.saved = web.SavedFrames(cfg)
    shot = frame()
    save_snapshot(shot, cfg.storage.snapshots_dir, cfg.detector)
    later = frame(T0 + timedelta(seconds=10))
    save_snapshot(later, cfg.storage.snapshots_dir, cfg.detector)
    at = web.wall(shot.time)
    assert json.loads(get(page, f"/api/snapshot?at={at}")) == {"at": at, "caption": notify.photo_caption(shot), "ago": None}
    page.notifier.clock = lambda: T0 + timedelta(minutes=2)
    assert json.loads(get(page, f"/api/snapshot?at={at}"))["ago"] == "2 min ago"
    assert json.loads(get(page, "/api/timeline?day=recent"))["frames"] == {"first": at, "steps": [10]}
    marked = get(page, f"/snapshot.jpg?at={at}")
    saved = page.saved.frame(shot.time)
    assert marked == notify.camera_photo(saved, cfg, marked=True).image
    assert get(page, f"/snapshot.jpg?at={at}&marked=0&size=small") == notify.camera_photo(saved, cfg, False, 800).image
    for path, code in ((f"/snapshot.jpg?at={at + 1}", 404), ("/snapshot.jpg?at=x", 400), (f"/api/snapshot?at={at - 1}", 404),
                       ("/snapshot.jpg?at=../../etc/passwd", 400)):
        with pytest.raises(urllib.error.HTTPError) as error:
            get(page, path)
        assert error.value.code == code


def test_sleep_logged_in_the_bot_or_on_the_page_shows_at_once(page):
    now = datetime.now().replace(second=0, microsecond=0)
    page.notifier.clock = lambda: now
    assert json.loads(get(page, "/api/timeline?day=recent"))["sleep"]["list"] == []
    page.notifier.press("nap:add:30")  # a button in the bot
    entry = json.loads(get(page, "/api/naps"))["entries"][0]
    assert entry["started"] == web.wall(now - timedelta(minutes=30))
    assert [period["start"] for period in json.loads(get(page, "/api/timeline?day=recent"))["sleep"]["list"]] == [
        entry["started"]
    ]
    post(page, "/api/press", {"data": f"nap:del:{entry['id']}"})  # on the page
    assert json.loads(get(page, "/api/timeline?day=recent"))["sleep"]["list"] == []
    start, end = now - timedelta(hours=3), now - timedelta(hours=2)
    post(page, "/api/command", {"text": f"/nap {start:%H:%M}-{end:%H:%M}"})  # by the clock, on the page
    assert [period["start"] for period in json.loads(get(page, "/api/timeline?day=recent"))["sleep"]["list"]] == [
        web.wall(start)
    ]


def test_thermometer_tiles_come_from_the_alarms_readings(cfg):
    cfg.thermometers.devices = [Thermometer(CRIB, "Crib"), Thermometer(ROOM, "Room")]
    notifier = notify.Notifier(cfg, live=False)
    now = datetime(2026, 12, 2, 3, 0)
    notifier.clock = lambda: now
    notifier.climate = ClimateWatch(cfg.thermometers, clock=lambda: now)
    notifier.climate.remember({CRIB: Reading(now, 16.84, 48, 2.84), ROOM: Reading(now - timedelta(hours=1), 25.0, 30, 2.4)})
    climate = web.WebPage(notifier, "127.0.0.1", 0).climate()
    crib, room = climate["tiles"]
    assert crib == {"name": "Crib", "temperature": "16.8", "details": "humidity 48%, battery 71%", "ago": None,
                    "off": ["cold"], "battery": None}
    assert room["ago"] == "1 h 00 min ago" and room["off"] == []  # an hour-old reading may be over
    assert room["battery"] == 'The battery in the thermometer "Room" is running low.'
    assert (climate["alarm"], climate["muted"], climate["ringing"]) == (True, False, False)
    # A tile showing the limit itself is not marked cold: the mark goes by the number shown.
    notifier.climate.remember({CRIB: Reading(now, 17.96, 48, 2.84)})
    crib = web.WebPage(notifier, "127.0.0.1", 0).climate()["tiles"][0]
    assert (crib["temperature"], crib["off"]) == ("18.0", [])
    notifier.climate.mute(2)
    climate = web.WebPage(notifier, "127.0.0.1", 0).climate()
    assert climate["muted"] and climate["status"] == ["The cold alarm is muted until 05:00."]


def test_answers_turn_into_what_the_page_shows():
    photo = web.answer(Photo(b"png", "Data as of 22:00", filename="chart.png", buttons=[[("Today", "chart:x")]]))
    assert photo == {"text": "Data as of 22:00", "image": "data:image/png;base64,cG5n",
                     "buttons": [[{"label": "Today", "data": "chart:x"}]]}
    assert web.answer("plain") == {"text": "plain", "buttons": []}
    assert web.answer(Reply("asked", [[("Yes", "a:1")]]))["buttons"] == [[{"label": "Yes", "data": "a:1"}]]
    assert web.answer(None) == {}


def test_only_the_pages_own_commands_and_json_are_taken(page):
    assert post(page, "/api/command", {"text": "/photo"}) == {}
    assert post(page, "/api/command", {"text": "/hello"}) == {}
    with pytest.raises(urllib.error.HTTPError) as error:
        post(page, "/api/command", {"text": "/nap"}, content_type="text/plain")
    assert error.value.code == 415
    assert post(page, "/api/press", {"data": "nap:del:" + "9" * 100}) == {}


def test_taken_port_does_not_stop_the_program(page, caplog):
    other = web.WebPage(page.notifier, "127.0.0.1", page.port)
    with caplog.at_level(logging.WARNING):
        other.start()
    assert f"could not start on port {page.port}" in caplog.text
    other.stop()


def test_port_out_of_range_is_refused(tmp_path):
    config = tmp_path / "config.yaml"
    config.write_text("web:\n  port: 80800\n")
    with pytest.raises(ValueError, match="web.port"):
        load_config(config)
