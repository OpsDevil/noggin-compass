import json
import logging
import urllib.error
import urllib.request
from datetime import datetime, timedelta

import numpy as np
import pytest

from noggin_compass import keychain, notify, telegram, web
from noggin_compass.climate import ClimateWatch
from noggin_compass.config import Config, Thermometer, load_config
from noggin_compass.head import HeadEstimate, Side
from noggin_compass.i18n import set_language
from noggin_compass.preview import Frame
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


def frame():
    image = np.full((300, 400, 3), 120, dtype=np.uint8)
    return Frame(image, None, HeadEstimate(Side.LEFT, 0.62), T0, ["Asleep for 40 min, since 21:20."])


def test_page_has_the_bots_nap_buttons_and_its_words(cfg):
    page = web.WebPage(notify.Notifier(cfg, live=False), "127.0.0.1", 0)
    setup = setup_of(page.html().decode())
    assert setup["quick"][:2] == [{"label": "15 min", "data": "nap:add:15"}, {"label": "30 min", "data": "nap:add:30"}]
    assert setup["mute"] == {"label": "Mute the cold alarm for 2 h", "data": "climate:mute:2"}
    assert setup["text"]["nap.btn.sleep"] == "Fell asleep now"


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


def test_chart_with_its_day_buttons_and_the_sleep_of_the_last_24_hours(page, cfg):
    storage = Storage(cfg.storage.db_path)
    now = datetime.now().replace(microsecond=0)
    for i in range(0, 1200, 2):
        storage.add(now - timedelta(seconds=1200 - i), HeadEstimate(Side.RIGHT, -0.8))
    storage.close()
    history = json.loads(get(page, "/api/history?day=recent"))
    assert history["image"].startswith("data:image/png;base64,")
    assert [tab["day"] for tab in history["tabs"]][:2] == ["recent", f"{now:%Y-%m-%d}"]
    assert history["sleep"] == page.notifier.sleep_text()
    day = json.loads(get(page, f"/api/history?day={now - timedelta(days=3):%Y-%m-%d}"))
    assert "sleep" not in day and len(day["tabs"]) == len(history["tabs"])
    with pytest.raises(urllib.error.HTTPError) as error:
        get(page, "/api/history?day=../../etc")
    assert error.value.code == 400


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
